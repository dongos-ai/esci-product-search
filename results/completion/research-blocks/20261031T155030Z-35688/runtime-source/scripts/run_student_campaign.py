"""Run one bounded block of the fixed 24-fit campaign; never open held-out labels.

Repeat after PARTIAL. A foreign GPU refusal stops immediately. Every fit is the full
one-epoch recipe; the worker's checkpoint guard validates data/source/optimizer identity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from itertools import tee
from pathlib import Path

from esci_search import config, student, teacher, text

_POOL_INPUTS = {}
_SCHEDULES = {}


def _pool_inputs(directory, metadata, template):
    """Verify canonical digests in bounded Arrow batches, never a full augmented text frame."""
    import polars as pl
    import pyarrow.parquet as pq

    status = text.catalog_cache_status()
    if not status["fresh"] or metadata["preparation"]["catalog_key"] != status["key"]:
        raise ValueError("completed fit catalog snapshot/cleaner changed")
    catalog_sha = student._sha256(text.products_clean_path())
    if catalog_sha != metadata["preparation"]["catalog_sha256"]:
        raise ValueError("completed fit cleaned catalog bytes changed")
    key = (
        metadata["pairs_sha256"],
        template,
        catalog_sha,
        student._sha256(Path(text.__file__)),
        student._sha256(Path(teacher.__file__)),
    )
    if key in _POOL_INPUTS:
        return _POOL_INPUTS[key]
    products = (
        text.product_frame(columns=text.TEMPLATES[template])
        if template != student.TEMPLATE
        else None
    )
    pair_digest = hashlib.sha256()
    query_norms, counts, seen = set(), {}, 0
    columns = ["query_id", "product_id", "query", "query_norm", "label_gain"]
    if products is None:
        columns.append("doc")

    def ordered_texts():
        nonlocal seen
        for batch in pq.ParquetFile(directory / "pairs.parquet").iter_batches(
            batch_size=8192, columns=columns
        ):
            frame = pl.from_arrow(batch)
            pair_digest.update(
                frame.select("query_id", "product_id", "label_gain")
                .write_csv(include_header=seen == 0)
                .encode()
            )
            seen += frame.height
            for norm, count in frame.group_by("query_norm").len().iter_rows():
                query_norms.add(norm)
                counts[norm] = counts.get(norm, 0) + count
            if products is None:
                docs = frame["doc"]
            else:
                frame = frame.join(
                    products, on="product_id", how="left", maintain_order="left", validate="m:1"
                )
                docs = text.doc_texts(frame, template)
            yield from zip(frame["query"], docs, strict=True)

    queries, docs = tee(ordered_texts())
    texts_sha = teacher.texts_sha256((q for q, _ in queries), (d for _, d in docs))
    if (
        seen != metadata["n_pairs"]
        or student._sha256(directory / "pairs.parquet") != metadata["pairs_sha256"]
    ):
        raise ValueError("completed fit pool changed during bounded verification")
    if student._sha256(text.products_clean_path()) != catalog_sha:
        raise ValueError("completed fit catalog changed during bounded verification")
    student._check_train_pool_queries(pl.DataFrame({"query_norm": sorted(query_norms)}), metadata)
    result = {
        "pairs_sha256": pair_digest.hexdigest(),
        "texts_sha256": texts_sha,
        "n_pairs": seen,
        "n_queries": len(query_norms),
    }
    _POOL_INPUTS[key] = result
    return result


def _pool_schedule(directory, metadata, seed):
    import polars as pl

    key = (metadata["pairs_sha256"], seed, student._sha256(Path(student.__file__)))
    if key not in _SCHEDULES:
        # Read only group names; full query/document texts are never materialized here.
        norms = pl.read_parquet(directory / "pairs.parquet", columns=["query_norm"])["query_norm"]
        batches = student.query_batches(norms.to_list(), batch_size=32, seed=seed, epochs=1)
        _SCHEDULES[key] = (len(batches), student._digest([b.tolist() for b in batches]))
    return _SCHEDULES[key]


def _augmented_teacher(directory, pool_meta, recorded):
    """Reuse the worker's metadata/checkpoint contract; exact target bytes were validated at fit."""
    target_dir = directory / "teacher-e1"
    current = json.loads((target_dir / "targets.json").read_text(encoding="utf-8"))
    if current != recorded or current.get("format") != "esci-student-pseudo-labels-v1":
        raise ValueError("completed distilled fit used another teacher target manifest")
    if student._digest(current["contract"]) != current["identity"]:
        raise ValueError("completed distilled fit teacher target identity mismatch")
    summaries, checkpoints = {}, {}
    for fold in (0, 1):
        name = f"f{fold}"
        summary, _, sha = teacher.trained(name, 1)
        summaries[name], checkpoints[name] = summary, sha
    contract = student.pool_target_contract(
        pool_meta, summaries, checkpoints, epochs=1, shard_size=current["contract"]["shard_size"]
    )
    if current["contract"] != contract:
        raise ValueError("completed distilled fit teacher checkpoint/scoring source changed")
    if student._sha256(target_dir / "targets.parquet") != current["target_sha256"]:
        raise ValueError("completed distilled fit teacher target bytes changed")


def specifications():
    arms = [
        ("distilled", "margin-mse", "tbc", True, "original-hybrid-aug"),
        ("label", "margin-mse", "tbc", True, "original-hybrid-aug"),
        ("distilled", "margin-mse", "tbc", False, "original-judged"),
        *[
            ("label", objective, "tbc", True, "original-hybrid-" + objective)
            for objective in ("binary-bce", "gain-mse", "class-ce")
        ],
        *[
            ("distilled", "margin-mse", template, True, "original-hybrid-" + template)
            for template in ("tbcb", "tbcd")
        ],
    ]
    # Start a label twin first: its real full-recipe timing needs no teacher targets.
    arms[0], arms[1] = arms[1], arms[0]
    return [
        {"variant": v, "objective": o, "template": t, "augmented": a, "experiment": e, "seed": s}
        for v, o, t, a, e in arms
        for s in (1, 2, 3)
    ]


def command(spec, *, device, max_minutes):
    args = [sys.executable, "-m", "esci_search.cli", "student", "train"]
    for name in ("variant", "seed", "objective", "template", "experiment"):
        args += ["--" + name.replace("_", "-"), str(spec[name])]
    args += [
        "--epochs",
        "1",
        "--batch-size",
        "32",
        "--lr",
        "2e-5",
        "--device",
        device,
        "--threads",
        "2",
        "--max-minutes",
        str(max_minutes),
    ]
    if spec["augmented"]:
        args += ["--pool", str(config.artifacts_dir() / "student/pools/B-hybrid-rrf-k200")]
    return args


def completed(spec):
    path = student.model_dir(spec["variant"], spec["seed"], experiment=spec["experiment"])
    if not (path / "train_summary.json").exists():
        return False
    summary, _ = student.trained(spec["variant"], spec["seed"], experiment=spec["experiment"])
    recipe = summary["recipe"]
    if student._digest(recipe) != summary.get("fingerprint"):
        raise ValueError(f"completed fit summary recipe fingerprint mismatch: {path}")
    for key in ("variant", "seed", "experiment"):
        if recipe.get(key) != spec[key] or summary.get(key) != spec[key]:
            raise ValueError(f"completed fit has another {key}: {path}")
    if recipe.get("smoke") is not False or recipe.get("source") != student._source_identity(
        student._resolve_source(student.MODEL_ID)
    ):
        raise ValueError(f"completed fit used another initial source or smoke recipe: {path}")
    if recipe["code_sha256"] != hashlib.sha256(Path(student.__file__).read_bytes()).hexdigest():
        raise ValueError(f"completed fit used another student implementation: {path}")
    if spec["augmented"]:
        directory = config.artifacts_dir() / "student/pools/B-hybrid-rrf-k200"
        _, metadata = student.load_pool(directory, columns=["query_id"])
        if recipe["candidate_pool"] != metadata:
            raise ValueError(f"completed fit used another augmented pool: {path}")
        inputs = _pool_inputs(directory, metadata, spec["template"])
        steps, order = _pool_schedule(directory, metadata, spec["seed"])
        if spec["variant"] == "distilled":
            _augmented_teacher(directory, metadata, recipe["teacher"])
    else:
        frame = student.split_pairs("train", template=spec["template"])
        inputs = {
            "pairs_sha256": hashlib.sha256(
                frame.select("query_id", "product_id", "label_gain").write_csv().encode()
            ).hexdigest(),
            "texts_sha256": teacher.texts_sha256(frame["query"], frame["doc"]),
            "n_pairs": frame.height,
            "n_queries": frame["query_norm"].n_unique(),
        }
        batches = student.query_batches(
            frame["query_norm"].to_list(), batch_size=32, seed=spec["seed"], epochs=1
        )
        steps, order = len(batches), student._digest([b.tolist() for b in batches])
        if recipe["candidate_pool"] != "judged-only; identical train candidates in both arms":
            raise ValueError(f"completed judged fit used another candidate source: {path}")
        if spec["variant"] == "distilled":
            _, targets = student.teacher_targets(
                frame.select("query_id", "product_id", "query_norm"), epochs=1
            )
            if recipe["teacher"] != targets:
                raise ValueError(f"completed judged fit teacher/target bytes changed: {path}")
    if spec["variant"] == "label" and recipe.get("teacher") is not None:
        raise ValueError(f"completed label fit unexpectedly used teacher targets: {path}")
    if (
        recipe.get("stop_at") != steps
        or summary.get("steps") != steps
        or recipe.get("batch_order_sha256") != order
        or summary.get("train_pairs") != inputs["n_pairs"]
        or summary.get("train_queries") != inputs["n_queries"]
        or recipe.get("pairs_sha256") != inputs["pairs_sha256"]
        or recipe.get("texts_sha256") != inputs["texts_sha256"]
    ):
        raise ValueError(f"completed fit current data/batch schedule changed: {path}")
    for key in ("objective", "template", "epochs", "batch_size_soft_cap", "lr"):
        expected = {
            "objective": spec["objective"],
            "template": spec["template"],
            "epochs": 1,
            "batch_size_soft_cap": 32,
            "lr": 2e-5,
        }[key]
        if recipe["loss" if key == "objective" else key] != expected:
            raise ValueError(f"completed fit has another recipe: {path}")
    expected = {
        "weight_decay": 0.01,
        "temperature": 2.0,
        "alpha": 0.7 if spec["variant"] == "distilled" else 0,
        "max_length": student.MAX_LEN,
        "classifier_initialization": "fresh normal head for all target ablations"
        if spec["objective"] in ("gain-mse", "binary-bce", "class-ce")
        else "same pretrained scalar head for matched arms",
    }
    if any(recipe.get(key) != value for key, value in expected.items()):
        raise ValueError(f"completed fit has another fixed campaign recipe: {path}")
    return True


def run(*, device="cuda", max_minutes=8, max_jobs=1, only=None):
    specs = specifications()
    if max_minutes <= 0 or max_jobs < 1:
        raise ValueError("positive block budget and job count required")
    if only:
        specs = [s for s in specs if f"{s['variant']}-s{s['seed']}-{s['experiment']}" == only]
        if not specs:
            raise ValueError("unknown fixed campaign fit")
    ran = 0
    for spec in specs:
        if completed(spec):
            continue
        argv = command(spec, device=device, max_minutes=max_minutes)
        print(json.dumps({"fit": spec, "argv": argv}), flush=True)
        result = subprocess.run(argv, cwd=config.REPO_ROOT, check=False)
        if result.returncode:
            return result.returncode
        if not completed(spec):
            # jobs.report deliberately exits zero for both DONE and PARTIAL. Completion
            # comes from the checked full-fit artifact, never the subprocess exit code.
            print("PARTIAL fixed student campaign fit; resume the same full recipe", flush=True)
            return 1
        ran += 1
        if ran == max_jobs:
            return 0 if all(completed(s) for s in specs) else 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-minutes", type=float, default=8)
    parser.add_argument("--max-jobs", type=int, default=1)
    parser.add_argument("--only")
    parser.add_argument("--list", action="store_true")
    options = parser.parse_args()
    if options.list:
        print(json.dumps(specifications(), indent=2))
    else:
        sys.exit(
            run(
                device=options.device,
                max_minutes=options.max_minutes,
                max_jobs=options.max_jobs,
                only=options.only,
            )
        )
