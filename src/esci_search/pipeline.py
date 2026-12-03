"""Resumable CPU reproduction driver. Agent-written (2026-10-30).

This reproduces the measured lexical/LambdaMART release. Dense and teacher/student GPU
experiments are separate commands and cannot be implied by this driver's DONE status.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from esci_search import config


def run_stages(stages, state_path: Path, *, identity: str, budget=None) -> bool:
    state_path = Path(state_path)
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    if state.get("identity") != identity:
        state = {"identity": identity, "completed": []}
    for stage in stages:
        name, action = stage[:2]
        ready = stage[2] if len(stage) > 2 else None
        if name in state["completed"] and ready is not None and ready():
            continue
        if budget is not None and budget.expired():
            return False
        print(f"[reproduce] {name}", flush=True)
        if action() is False:
            return False
        if ready is not None and not ready():
            raise ValueError(f"stage {name} returned success without valid outputs")
        if name not in state["completed"]:
            state["completed"].append(name)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        temp = state_path.with_suffix(".part")
        temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temp.replace(state_path)
    return True


def reproduce(*, max_minutes=8, B=1000) -> bool:
    from esci_search import bm25, data, evaluation, jobs, ltr, runs, serving, text
    from esci_search import retrieval_lexical as lexical

    if max_minutes <= 0:
        raise ValueError("max-minutes must be positive")
    budget = jobs.Budget(max_minutes)
    identity = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        identity.update(path.name.encode())
        identity.update(path.read_bytes())
    identity.update(str(B).encode())
    identity.update(str(config.data_root().resolve()).encode())
    prepared = config.prepared_dir() / "us_train_dev.parquet"
    for source in (prepared, config.prepared_dir() / "us_products.parquet",
                   config.prepared_dir() / "us_test_candidates.parquet"):
        if source.is_file():
            identity.update(serving.sha256(source).encode())

    def prepare():
        if not prepared.exists():
            data.download()
            if not data.verify():
                raise ValueError("downloaded dataset verification failed")
            data.prepare()
        text.product_frame(build=True)

    def build_lexical():
        k1, b = lexical.selected_config()
        path = lexical.index_dir(k1, b)
        valid = False
        if (path / "manifest.json").exists():
            meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            valid = all((path / name).is_file() and serving.sha256(path / name) == digest
                        for name, digest in meta["files_sha256"].items())
        if not valid:
            lexical.build_index(k1, b)

    def selected_seed():
        values = {}
        labels = runs.labels("dev")
        for seed in (1, 2, 3):
            from esci_search import evaluator, reporting
            run = runs.read_run("A", "dev", ltr.system_name(seed))
            values[seed] = evaluator.aggregate(evaluator.evaluate_frame(run, labels))["ndcg"]
        return reporting.median_seed(values)

    def publish():
        selected = selected_seed()
        target = serving.build_bundle(ltr_model=ltr.model_path(seed=selected))
        config.results_dir().mkdir(parents=True, exist_ok=True)
        (config.results_dir() / "local_bundle.json").write_text(
            json.dumps({"path": str(target), "bundle_id": target.name,
                        "scope": "lexical retrieval + lexical LambdaMART; no distilled model"}, indent=2),
            encoding="utf-8")

    def checked(action):
        try:
            action()
            return True
        except (OSError, ValueError, RuntimeError, KeyError):
            return False

    def run_ready(protocol, split, system):
        return checked(lambda: evaluation.read_verified_run(runs.run_path(protocol, split, system)))

    def models_ready(negation):
        return all(checked(lambda seed=seed: ltr.load_model(
            ltr.model_path(seed=seed, with_negation=negation))) for seed in (1, 2, 3))

    def ltr_runs_ready(negation):
        return all(run_ready("A", "dev", ltr.system_name(seed, with_negation=negation))
                   for seed in (1, 2, 3))

    def lexical_index_ready():
        try:
            path = lexical.index_dir(*lexical.selected_config())
            meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            return all((path / name).is_file() and serving.sha256(path / name) == digest
                       for name, digest in meta["files_sha256"].items())
        except (OSError, ValueError, RuntimeError, KeyError):
            return False

    def evidence_ready():
        try:
            report = json.loads((config.results_dir() / "completion" / "evaluation.json").read_text(encoding="utf-8"))
            if report["bootstrap_replicates"] != B:
                return False
            for protocol, key in (("A", "systems"), ("B", "retrieval")):
                actual = {p.stem: serving.sha256(p) for p in (config.runs_dir() / protocol / "dev").glob("*.parquet")}
                recorded = {name: row["sha256"] for name, row in report[key].items()}
                if actual != recorded:
                    return False
            return True
        except (OSError, ValueError, KeyError):
            return False

    def bundle_ready():
        try:
            local = json.loads((config.results_dir() / "local_bundle.json").read_text(encoding="utf-8"))
            serving.verify_bundle(Path(local["path"]))
            return True
        except (OSError, ValueError, KeyError):
            return False

    def catalog_rank():
        from esci_search.commands.ltr import score_bounded
        return score_bounded(split="dev", seeds=(selected_seed(),), input_system="B-bm25",
                             input_k=200, output_k=50, max_minutes=budget.remaining_s() / 60)

    def catalog_rank_ready():
        seed = selected_seed()
        system = f"B-ltr-lexical-s{seed}"
        path = runs.run_path("B", "dev", system)
        if not run_ready("B", "dev", system):
            return False
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return (meta.get("model_sha256") == serving.sha256(ltr.model_path(seed=seed))
                and meta.get("feature_signature") == ltr.feature_signature()
                and meta.get("config", {}).get("input_k") == 200
                and meta.get("config", {}).get("output_k") == 50
                and meta.get("config", {}).get("source_sha256") == serving.sha256(runs.run_path("B", "dev", "B-bm25")))

    stages = [
        ("prepare", prepare, lambda: prepared.is_file() and text.catalog_cache_status()["fresh"]),
        ("bm25-index", lambda: bm25.build_index(workers=2, budget=budget), lambda: bm25.index_status()["ready"]),
        ("bm25-tune", lambda: bm25.tune(workers=2, budget=budget), lambda: checked(bm25.tuned_params)),
        ("bm25-runs", lambda: bm25.write_runs(["train", "dev"]),
         lambda: all(run_ready("A", split, name) for split in ("train", "dev")
                     for name in ("L1-bm25-tuned", "L1-bm25-untuned"))),
        ("lexical-postings", lambda: lexical.build_postings(workers=2, budget=budget),
         lambda: checked(lexical.load_postings)),
        ("lexical-tune", lambda: lexical.tune(threads=2, budget=budget)[0],
         lambda: checked(lexical.selected_config)),
        ("lexical-index", build_lexical, lexical_index_ready),
        ("lexical-dev-run", lambda: lexical.write_runs(["dev"], threads=2, budget=budget),
         lambda: run_ready("B", "dev", "B-bm25")),
        ("ltr-train", lambda: ltr.train(seeds=(1, 2, 3)), lambda: models_ready(True)),
        ("ltr-dev-runs", lambda: ltr.score(split="dev", seeds=(1, 2, 3)), lambda: ltr_runs_ready(True)),
        ("ltr-noneg-train", lambda: ltr.train(seeds=(1, 2, 3), with_negation=False), lambda: models_ready(False)),
        ("ltr-noneg-runs", lambda: ltr.score(split="dev", seeds=(1, 2, 3), with_negation=False), lambda: ltr_runs_ready(False)),
        ("catalog-ltr-dev-run", catalog_rank, catalog_rank_ready),
        ("evaluation", lambda: evaluation.evaluate_available(B=B), evidence_ready),
        ("bundle", publish, bundle_ready),
        ("manifest", runs.write_manifest),
    ]
    return run_stages(stages, config.artifacts_dir() / "reproduce-cpu.json",
                      identity=identity.hexdigest(), budget=budget)
