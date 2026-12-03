"""Refresh current campaign progress from completed, verified artifacts; no test-label reads."""

from __future__ import annotations

import hashlib
import json
import time

from run_student_campaign import completed, specifications

from esci_search import config, sealing, student, teacher


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report():
    teachers = []
    for variant in ("full", "f0", "f1"):
        path = teacher.model_dir(variant) / "train_summary.json"
        if path.exists():
            summary, _, weights = teacher.trained(variant)
            teachers.append(
                {
                    "variant": variant,
                    "status": "complete",
                    "steps": summary["steps"],
                    "steps_total": summary["steps_total"],
                    "evidence": str(path),
                    "sha256": sha(path),
                    "weights_sha256": weights,
                }
            )
        else:
            teachers.append({"variant": variant, "status": "pending"})
    fits = []
    for spec in specifications():
        directory = student.model_dir(spec["variant"], spec["seed"], experiment=spec["experiment"])
        done = completed(spec)
        status = (
            "complete"
            if done
            else "partial"
            if (directory / "checkpoint.pt").exists()
            else "pending"
        )
        fits.append({**spec, "status": status, "directory": str(directory)})
    results = config.results_dir()
    evidence = {
        "hybrid_retrieval": results / "hybrid_full_dev.json",
        "augmented_ltr": results / "augmented_ltr_dev.json",
        "error_review": results / "error_analysis/L5-lambdamart-s1-vs-L1-bm25-tuned-v2.json",
        "http_baseline": results / "loadtest/20261031T002609Z-387258.json",
        "serving_pilot": config.artifacts_dir()
        / "serving-runs/pilots/B-serving-2fce-pilot-v2/pilot-run.json",
        "teacher_quality_gate": results / "teacher-gate-dev.json",
        "family1": results / "confirmatory/family1.json",
        "family2": results / "confirmatory/family2.json",
    }
    stages = [
        {
            "id": key,
            "status": "recorded" if path.exists() else "pending",
            "evidence": str(path),
            "sha256": sha(path) if path.exists() else None,
        }
        for key, path in evidence.items()
    ]
    reads = [
        row["purpose"] for row in sealing.ledger_entries() if row["purpose"] in sealing.FAMILIES
    ]
    return {
        "schema_version": 1,
        "status": "in_progress",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "full original research campaign; a recorded pilot or CPU release does not imply completion",
        "teacher_fits": {
            "planned": 3,
            "complete": sum(t["status"] == "complete" for t in teachers),
            "fits": teachers,
        },
        "student_fits": {
            "planned": 24,
            "complete": sum(f["status"] == "complete" for f in fits),
            "partial": sum(f["status"] == "partial" for f in fits),
            "fits": fits,
        },
        "retriever_fits": {
            "planned": 9,
            "scope": "separate 3-arm, 3-seed add-on; see per-fit training manifests",
        },
        "stages": stages,
        "confirmatory_families_read": reads,
        "limitations": [
            "Development comparisons are selection affected.",
            "No shopper conversion experiment was observed.",
            "Local host measurements are not a cloud SLA or cloud bill.",
            "Public pretrained checkpoints have unverified ESCI exposure.",
        ],
    }


if __name__ == "__main__":
    report = build_report()
    target = config.results_dir() / "research_campaign.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(
        json.dumps(
            {
                "path": str(target),
                "status": report["status"],
                "teacher_fits_complete": report["teacher_fits"]["complete"],
                "student_fits_complete": report["student_fits"]["complete"],
                "confirmatory_families_read": report["confirmatory_families_read"],
            },
            indent=2,
        )
    )
