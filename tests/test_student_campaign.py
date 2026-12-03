"""Campaign scheduling cannot turn an unfinished or refused fit into completion."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def campaign():
    path = Path(__file__).parents[1] / "scripts/run_student_campaign.py"
    spec = importlib.util.spec_from_file_location("student_campaign", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_grid_is_24_full_epoch_fits_with_no_smoke_limits(campaign):
    specs = campaign.specifications()
    assert len(specs) == 24
    assert len({(s["variant"], s["seed"], s["experiment"]) for s in specs}) == 24
    for spec in specs:
        argv = campaign.command(spec, device="cuda", max_minutes=8)
        assert "--smoke" not in argv and "--max-steps" not in argv
        assert argv[argv.index("--epochs") + 1] == "1"
        assert ("--pool" in argv) == spec["augmented"]


def test_foreign_gpu_refusal_stops_without_attempting_next_fit(campaign, monkeypatch):
    calls = []
    monkeypatch.setattr(campaign, "completed", lambda spec: False)
    monkeypatch.setattr(
        campaign.subprocess,
        "run",
        lambda *a, **kw: calls.append(a) or SimpleNamespace(returncode=3),
    )
    assert campaign.run(max_jobs=24) == 3
    assert len(calls) == 1


def test_zero_exit_with_unfinished_fit_is_partial(campaign, monkeypatch):
    monkeypatch.setattr(campaign, "completed", lambda spec: False)
    monkeypatch.setattr(campaign.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert campaign.run() == 1


@pytest.fixture
def completed_fit(campaign, tmp_path, monkeypatch):
    import polars as pl

    from esci_search import runs, student, teacher, text

    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    source = tmp_path / "initial"
    source.mkdir()
    (source / "config.json").write_text('{"num_hidden_layers":6}')
    (source / "model.safetensors").write_bytes(b"synthetic initial weights")
    monkeypatch.setattr(student, "_resolve_source", lambda _: source)
    norms = [next(f"q{n}" for n in range(100) if runs.fold_of(f"q{n}") == fold) for fold in (0, 1)]
    products = pl.DataFrame(
        {
            "product_id": ["a", "b"],
            "title": ["apple", "water"],
            "brand": ["", ""],
            "color": ["", ""],
            "bullets": ["red fruit", "blue bottle"],
            "description": ["fresh", "drink"],
        }
    )
    catalog = tmp_path / "catalog.parquet"
    products.write_parquet(catalog)
    catalog_key = {"source_sha256": "synthetic raw", "cleaning_sha256": "synthetic cleaner"}
    monkeypatch.setattr(text, "products_clean_path", lambda: catalog)
    monkeypatch.setattr(text, "catalog_cache_status", lambda: {"fresh": True, "key": catalog_key})
    monkeypatch.setattr(
        text,
        "product_frame",
        lambda columns=None: products.select("product_id", *(columns or text.PRODUCT_FIELDS)),
    )
    frame = pl.DataFrame(
        {
            "query_id": [1, 1, 2, 2],
            "product_id": ["a", "b", "a", "b"],
            "query": [norms[0]] * 2 + [norms[1]] * 2,
            "query_norm": [norms[0]] * 2 + [norms[1]] * 2,
            "label_gain": pl.Series([1, 0, 1, 0], dtype=pl.Float32),
            "label_weight": [1.0] * 4,
        }
    )
    rendered = products.select(
        "product_id",
        text.doc_text_expr("tbc").alias("doc"),
        text.doc_text_expr("tbcb").alias("teacher_doc"),
    )
    frame = frame.join(rendered, on="product_id", how="left", maintain_order="left")
    monkeypatch.setattr(
        runs,
        "candidates",
        lambda split: frame.select("query_id", "product_id", "query", "query_norm"),
    )
    pool = student.config.artifacts_dir() / "student/pools/B-hybrid-rrf-k200"
    pool.mkdir(parents=True)
    frame.write_parquet(pool / "pairs.parquet", row_group_size=2)
    contract = {
        "query_sha256": teacher.queries_sha256(norms),
        "texts_sha256": teacher.texts_sha256(frame["query"], frame["teacher_doc"]),
    }
    pool_meta = {
        "format": "esci-student-pool-v1",
        "split": "train",
        "identity": student._digest(contract),
        "contract": contract,
        "pairs_sha256": student._sha256(pool / "pairs.parquet"),
        "n_pairs": 4,
        "preparation": {"catalog_sha256": student._sha256(catalog), "catalog_key": catalog_key},
    }
    (pool / "pool.json").write_text(json.dumps(pool_meta))

    def build(*, variant="label", template="tbc", augmented=True, spec_override=None):
        spec = spec_override or next(
            dict(s)
            for s in campaign.specifications()
            if s["variant"] == variant and s["template"] == template and s["augmented"] == augmented
        )
        variant, template, augmented = spec["variant"], spec["template"], spec["augmented"]
        directory = student.model_dir(variant, spec["seed"], experiment=spec["experiment"])
        (directory / "final").mkdir(parents=True)
        (directory / "final" / "config.json").write_text('{"num_hidden_layers":6}')
        (directory / "final" / "model.safetensors").write_bytes(b"synthetic fitted weights")
        target_meta = None
        teacher_dirs = {}
        if variant == "distilled":
            summaries, shas = {}, {}
            for fold in (0, 1):
                name = f"f{fold}"
                folder = tmp_path / "teachers" / name
                (folder / "final").mkdir(parents=True, exist_ok=True)
                weights = folder / "final" / "model.safetensors"
                weights.write_bytes(name.encode())
                shas[name] = student._sha256(weights)
                summaries[name] = {
                    "fingerprint": name * 32,
                    "final_weights_sha256": shas[name],
                    "recipe": {"max_length": 512},
                    "data": {"train_queries_sha256": teacher.queries_sha256([norms[fold]])},
                }
                (folder / "train_summary.json").write_text(json.dumps(summaries[name]))
                teacher_dirs[name] = folder
            monkeypatch.setattr(teacher, "model_dir", lambda name, epochs=1: teacher_dirs[name])
            target_dir = pool / "teacher-e1"
            target_dir.mkdir(exist_ok=True)
            targets = frame.select("query_id", "product_id").with_columns(
                pl.Series("trained_fold", [1 - runs.fold_of(q) for q in frame["query_norm"]]),
                pl.Series("teacher_score", [0.5, 0.1, 0.6, 0.1]),
            )
            targets.write_parquet(target_dir / "targets.parquet")
            target_contract = student.pool_target_contract(
                pool_meta, summaries, shas, epochs=1, shard_size=512
            )
            target_meta = {
                "format": "esci-student-pseudo-labels-v1",
                "identity": student._digest(target_contract),
                "contract": target_contract,
                "target_sha256": student._sha256(target_dir / "targets.parquet"),
                "proof": student.validate_augmented_teacher(frame, targets, summaries),
            }
            (target_dir / "targets.json").write_text(json.dumps(target_meta))
            if not augmented:
                for fold in (0, 1):
                    name = f"f{fold}"
                    logits = (
                        frame.filter(
                            pl.col("query_norm").map_elements(
                                lambda q, fold=fold: runs.fold_of(q) != fold,
                                return_dtype=pl.Boolean,
                            )
                        )
                        .select("query_id", "product_id")
                        .with_columns(
                            *[
                                pl.lit(float(i)).alias(f"logit_{c.lower()}")
                                for i, c in enumerate(teacher.CLASSES)
                            ]
                        )
                    )
                    logits_path = teacher.logits_path(name, "train", 1)
                    logits_path.parent.mkdir(parents=True, exist_ok=True)
                    logits.write_parquet(logits_path)
                    logits_path.with_suffix(".json").write_text(
                        json.dumps(
                            {
                                "variant": name,
                                "split": "train",
                                "checkpoint_sha256": shas[name],
                                "parquet_sha256": student._sha256(logits_path),
                                "n_rows": logits.height,
                            }
                        )
                    )
                _, target_meta = student.teacher_targets(
                    frame.select("query_id", "product_id", "query_norm"), epochs=1
                )
                monkeypatch.setattr(student, "split_pairs", lambda split, template="tbc": frame)
        docs = (
            frame["doc"]
            if template == "tbc"
            else text.doc_texts(
                frame.drop("doc").join(products, on="product_id", maintain_order="left"), template
            )
        )
        batches = student.query_batches(
            frame["query_norm"].to_list(), batch_size=32, seed=spec["seed"], epochs=1
        )
        recipe = {
            "variant": variant,
            "seed": spec["seed"],
            "experiment": spec["experiment"],
            "epochs": 1,
            "source": student._source_identity(source),
            "batch_size_soft_cap": 32,
            "lr": 2e-5,
            "weight_decay": 0.01,
            "temperature": 2.0,
            "alpha": 0.7 if variant == "distilled" else 0,
            "max_length": student.MAX_LEN,
            "template": template,
            "loss": spec["objective"],
            "classifier_initialization": "fresh normal head for all target ablations"
            if spec["objective"] in ("gain-mse", "binary-bce", "class-ce")
            else "same pretrained scalar head for matched arms",
            "candidate_pool": pool_meta
            if augmented
            else "judged-only; identical train candidates in both arms",
            "teacher": target_meta,
            "stop_at": len(batches),
            "smoke": False,
            "pairs_sha256": hashlib.sha256(
                frame.select("query_id", "product_id", "label_gain").write_csv().encode()
            ).hexdigest(),
            "texts_sha256": teacher.texts_sha256(frame["query"], docs),
            "batch_order_sha256": student._digest([b.tolist() for b in batches]),
            "code_sha256": student._sha256(Path(student.__file__)),
        }
        summary = {
            "status": "complete",
            "smoke": False,
            "variant": variant,
            "seed": spec["seed"],
            "experiment": spec["experiment"],
            "recipe": recipe,
            "fingerprint": student._digest(recipe),
            "source_final": student._source_identity(directory / "final"),
            "steps": len(batches),
            "train_pairs": 4,
            "train_queries": 2,
        }
        path = directory / "train_summary.json"
        path.write_text(json.dumps(summary))
        return SimpleNamespace(
            spec=spec,
            summary=summary,
            path=path,
            pool=pool,
            frame=frame,
            teacher_dirs=teacher_dirs,
            source=source,
        )

    return build


@pytest.mark.parametrize("change", ["source", "seed", "variant", "experiment", "fingerprint"])
def test_completed_refuses_foreign_or_inconsistent_recipe(campaign, completed_fit, change):
    fit = completed_fit()
    assert campaign.completed(fit.spec)
    if change == "source":
        fit.summary["recipe"]["source"] = campaign.student._source_identity(
            fit.path.parent / "final"
        )
    elif change == "fingerprint":
        fit.summary["fingerprint"] = "wrong"
    else:
        value = (
            3 if change == "seed" else "distilled" if change == "variant" else "another-experiment"
        )
        fit.summary[change] = fit.summary["recipe"][change] = value
    if change != "fingerprint":
        fit.summary["fingerprint"] = campaign.student._digest(fit.summary["recipe"])
    fit.path.write_text(json.dumps(fit.summary))
    with pytest.raises(ValueError):
        campaign.completed(fit.spec)


@pytest.mark.parametrize("change", ["target_bytes", "teacher_weights", "target_metadata"])
def test_completed_distilled_refuses_changed_teacher_or_targets(campaign, completed_fit, change):
    fit = completed_fit(variant="distilled")
    assert campaign.completed(fit.spec)
    if change == "target_bytes":
        path = fit.pool / "teacher-e1/targets.parquet"
        path.write_bytes(path.read_bytes() + b"changed")
    elif change == "teacher_weights":
        (fit.teacher_dirs["f0"] / "final/model.safetensors").write_bytes(b"changed teacher")
    else:
        path = fit.pool / "teacher-e1/targets.json"
        data = json.loads(path.read_text())
        data["identity"] = "wrong"
        path.write_text(json.dumps(data))
    with pytest.raises((ValueError, campaign.teacher.MismatchError)):
        campaign.completed(fit.spec)


@pytest.mark.parametrize("template", ["tbc", "tbcb", "tbcd"])
def test_completed_streams_augmented_texts_for_each_fixed_template(
    campaign, completed_fit, monkeypatch, template
):
    import polars as pl

    fit = completed_fit(variant="distilled", template=template)
    real_read = pl.read_parquet

    def projected_only(path, *args, **kwargs):
        if Path(path) == fit.pool / "pairs.parquet":
            assert kwargs.get("columns") in (["query_id"], ["query_norm"])
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(pl, "read_parquet", projected_only)
    assert campaign.completed(fit.spec)
    fit.summary["recipe"]["texts_sha256"] = "another-rendered-input"
    fit.summary["fingerprint"] = campaign.student._digest(fit.summary["recipe"])
    fit.path.write_text(json.dumps(fit.summary))
    with pytest.raises(ValueError, match="data/batch"):
        campaign.completed(fit.spec)


@pytest.mark.parametrize("source", ["initial", "pool", "catalog"])
def test_completed_rechecks_actual_bytes_after_a_successful_cached_check(
    campaign, completed_fit, source
):
    fit = completed_fit()
    assert campaign.completed(fit.spec)
    path = (
        fit.source / "model.safetensors"
        if source == "initial"
        else fit.pool / "pairs.parquet"
        if source == "pool"
        else campaign.text.products_clean_path()
    )
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises((ValueError, campaign.student.MismatchError)):
        campaign.completed(fit.spec)


def test_completed_judged_fit_reuses_full_crossfit_target_validation(campaign, completed_fit):
    import polars as pl

    fit = completed_fit(variant="distilled", augmented=False)
    assert campaign.completed(fit.spec)
    path = campaign.teacher.logits_path("f0", "train", 1)
    pl.read_parquet(path).with_columns(pl.col("logit_e") + 1).write_parquet(path)
    metadata = json.loads(path.with_suffix(".json").read_text())
    metadata["parquet_sha256"] = campaign.student._sha256(path)
    path.with_suffix(".json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="teacher/target"):
        campaign.completed(fit.spec)


@pytest.mark.parametrize("position", range(24))
def test_each_fixed_campaign_fit_can_be_recognized_without_loading_models(
    campaign, completed_fit, position
):
    fit = completed_fit(spec_override=campaign.specifications()[position])
    assert campaign.completed(fit.spec)
