"""Synthetic prospective builder; every test-label boundary is forbidden."""

import hashlib
import importlib.util
import json
from pathlib import Path

import polars as pl
import pytest

from esci_search import config, confirmatory, runs, sealing, text


def test_train_b_catalog_metadata_proves_complete_population(builder, inputs):
    population = builder._population(
        "test", (config.prepared_dir() / "us_test_candidates.parquet").read_bytes()
    )
    system = f"B-train-b-ltr-{'a' * 20}-s1"
    frame = population.filter(pl.col("query_id") != 0).select("query_id").with_columns(
        product_id=pl.lit("catalog-product"), score=pl.lit(1.0), rank=pl.lit(1)
    )
    metadata = {
        "rung": "L5-train-B",
        "seed": 1,
        "config": {"pairing_identity": "a" * 64},
        "query_population": 20,
        "query_ids": list(range(20)),
        "empty_queries": [0],
        "labels_used_for_predictions": False,
    }

    def verify():
        return builder._verified_run("B/" + system, "test", population, builder.Snapshot())

    runs.write_run(frame, protocol="B", split="test", system=system, meta=metadata)
    assert verify()[0].height == 19
    for bad in (
        {"empty_queries": []},
        {"query_population": 19},
        {"complete": False},
        {"config": {"pairing_identity": "b" * 64}},
    ):
        runs.write_run(frame, protocol="B", split="test", system=system, meta={**metadata, **bad})
        with pytest.raises(ValueError, match="population/empty-query proof"):
            verify()


@pytest.fixture
def builder():
    path = Path(__file__).parents[1] / "scripts/prepare_preregistration.py"
    assert path.exists(), "prospective builder is not implemented"
    spec = importlib.util.spec_from_file_location("prereg_builder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def inputs(builder, tmp_path, monkeypatch):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "access.jsonl"))
    output = tmp_path / "prereg/prereg.yaml"
    monkeypatch.setattr(config, "prereg_path", lambda: output)
    monkeypatch.setattr(
        sealing, "open_test_qrels", lambda *a, **k: pytest.fail("test-label API forbidden")
    )
    monkeypatch.setattr(
        confirmatory, "evaluate_family", lambda *a, **k: pytest.fail("family execution forbidden")
    )
    original_labels = runs.labels

    def labels(split):
        assert split == "dev", "only dev labels may be requested"
        return original_labels(split)

    monkeypatch.setattr(runs, "labels", labels)
    prepared = config.prepared_dir()
    prepared.mkdir(parents=True)

    def candidates(qids):
        rows = []
        for qid in qids:
            source = ("negations", "parse_pattern", "behavioral")[qid % 3]
            query = f"bar without nuts {qid}" if qid % 3 == 0 else f"query {qid}"
            norm = "seen in train" if qid in (19, 900) else query
            for label in ("E", "I"):
                rows.append(
                    {
                        "query_id": qid,
                        "query": query,
                        "query_norm": norm,
                        "product_id": f"p{qid}{label}",
                        "source": source,
                        "esci_label": label,
                    }
                )
        return pl.DataFrame(rows)

    train = candidates([900]).with_columns(role=pl.lit("train"))
    dev = candidates(range(100, 120)).with_columns(role=pl.lit("dev"))
    test = candidates(range(20)).drop("esci_label")
    pl.concat([train, dev]).write_parquet(prepared / "us_train_dev.parquet")
    test.write_parquet(prepared / "us_test_candidates.parquet")
    catalog = text.products_clean_path()
    catalog.parent.mkdir(parents=True)
    pids = pl.concat([dev.select("product_id"), test.select("product_id")])["product_id"]
    pl.DataFrame(
        {
            "product_id": pids,
            "title": ["nuts"] * len(pids),
            "brand": [""] * len(pids),
            "color": [""] * len(pids),
            "bullets": [""] * len(pids),
        }
    ).write_parquet(catalog)
    clusters = config.artifacts_dir() / "catalog/dup_clusters.parquet"
    pl.DataFrame({"product_id": pids, "cluster_id": pids}).write_parquet(clusters)
    roles = {
        "served": "A/L7-distilled-s1-original-hybrid-aug-onnx-l64-b20-fp32",
        "teacher": "A/L6-ce-full-e1",
        "best_l3": "A/L3-bge-reranker-base",
        "readme": "A/L4-readme-s1",
        "distilled": "A/L7-distilled-s1-original-hybrid-aug",
        "label_twin": "A/L7-label-twin-s1-original-hybrid-aug",
        "fp32_student": "A/L7-distilled-s1-original-hybrid-aug-onnx-l64-b20-fp32",
        "int8_student": "A/L7-distilled-s1-original-hybrid-aug-onnx-l64-b20-int8",
        "fused": "B/B-fused-ltr-s1",
        "bm25_A": "A/L1-bm25-tuned",
        "bm25_B": "B/B-bm25",
        "finetuned_dense": "B/B-trained-dense-mined-s1-example",
        "base_dense": "B/B-dense",
        "final_pipeline": "B/B-serving-final",
        "fix": "A/L5-lambdamart-s1",
        "no_fix": "A/L5-lambdamart-noneg-s1",
    }
    for key in set(roles.values()):
        protocol, name = key.split("/")
        for split, frame in (("dev", dev), ("test", test)):
            perfect = key != roles["bm25_A"]
            out = frame.select("query_id", "product_id").with_columns(
                score=pl.col("product_id").str.ends_with("E").cast(pl.Float64)
                * (1 if perfect else -1)
            )
            if protocol == "B":
                out = out.with_columns(
                    rank=pl.when(pl.col("product_id").str.ends_with("E")).then(1).otherwise(2)
                )
            training = {
                "variant": "label" if name.startswith("L7-label-twin-") else "distilled",
                "experiment": "original-hybrid-aug",
                "seed": 1,
                "source": {"identity": "same initial pretrained scalar checkpoint"},
                "template": "tbc",
                "max_length": 64,
                "epochs": 1,
                "batch_size_soft_cap": 32,
                "lr": 2e-5,
                "weight_decay": 0.01,
                "temperature": 2.0,
                "alpha": 0 if name.startswith("L7-label-twin-") else 0.7,
                "loss": "margin-mse",
                "classifier_initialization": "same pretrained scalar head for matched arms",
                "teacher": None
                if name.startswith("L7-label-twin-")
                else {"identity": "cross-fit targets"},
                "stop_at": 12,
                "smoke": False,
                "candidate_pool": "matched pool",
                "pairs_sha256": "matched pairs",
                "texts_sha256": "matched texts",
                "batch_order_sha256": "matched schedule",
                "code_sha256": "same frozen student implementation",
            }
            meta = {
                "seed": 1,
                "config": {
                    "training": training,
                    "quantized": name.endswith("int8"),
                    "batch_size": 20,
                },
                "model_ids": {
                    "training_fingerprint": hashlib.sha256(
                        json.dumps(training, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                },
            }
            runs.write_run(out, protocol=protocol, split=split, system=name, meta=meta)
    monkeypatch.setattr(
        text,
        "slice_table",
        lambda split: (
            (dev if split == "dev" else test)
            .select("query_id", "query_norm", "source")
            .unique()
            .sort("query_id")
            .with_columns(
                negation=(pl.col("source") == "negations"),
                negation_checkable=(pl.col("source") == "negations"),
            )
        ),
    )
    monkeypatch.setattr(
        text,
        "negation_violations",
        lambda frame, split, **kwargs: (
            dev.select("query_id")
            .unique()
            .sort("query_id")
            .filter(pl.col("query_id") % 3 == 0)
            .with_columns(pl.lit(0.25).alias("flagged@1"))
        ),
    )
    evidence = tmp_path / "selection-evidence.json"
    evidence.write_text('{"scope":"synthetic dev selection; no test labels"}')
    request = {
        "roles": roles,
        "operating_choice": {
            "rerank_k": 20,
            "max_length": 64,
            "precision": "fp32",
            "rule": "synthetic",
        },
        "selected_seeds": {
            role: (1 if "-s1" in system else None) for role, system in roles.items()
        },
        "dev_trial_counts": {role: 3 for role in roles},
        "evidence": {"selection": {"path": str(evidence), "sha256": runs._sha256(evidence)}},
        "descriptive_runs": [],
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(request))
    return path, output, request


def test_exact_families_margins_population_slices_and_prospective_schema(builder, inputs):
    path, output, request = inputs
    spec = builder.prepare(path)
    assert output.exists() and confirmatory.load_registration() == spec
    assert spec["phase"] == "frozen" and spec["bootstrap_replicates"] == 10000 and spec["seed"] == 0
    f1, f2 = spec["families"]["family1"], spec["families"]["family2"]
    assert len(f1["comparisons"]) == 8 and len(f2["comparisons"]) == 2
    assert f1["alpha"] == f2["alpha"] == 0.05
    assert len(f1["secondary_slices"]["comparisons"]) == 4
    assert f1["secondary_slices"]["alpha"] == 0.05
    gain = (
        spec["development"]["systems"][request["roles"]["teacher"]]["metrics"]["ndcg"]
        - spec["development"]["systems"][request["roles"]["bm25_A"]]["metrics"]["ndcg"]
    )
    assert spec["compression_margins"] == pytest.approx(
        {"total": gain * 0.1, "distill": gain * 0.075, "int8": gain * 0.025}
    )
    assert 19 not in spec["primary_query_ids"] and len(spec["primary_query_ids"]) == 19
    assert (
        spec["catalog_cluster_credit"]
        and spec["descriptive_clustered_protocol_a"]
        and spec["descriptive_plain_protocol_b"]
    )
    assert len(spec["descriptive_gain_tables"]) == 4
    assert f1["retained_gain"] == {
        "metric": "ndcg",
        "student": request["roles"]["served"],
        "teacher": request["roles"]["teacher"],
        "baseline": request["roles"]["bm25_A"],
    }
    assert all(
        "development_difference" in row and "development_power" in row for row in f1["comparisons"]
    )
    assert all(
        row["corroborating_metrics"] == ["dcg@10_upper"]
        for row in [f1["comparisons"][-1], *f2["comparisons"]]
    )
    assert sealing.ledger_entries() == []


def test_identical_replay_keeps_actual_original_freeze_time_and_bytes(builder, inputs):
    path, output, _ = inputs
    first = builder.prepare(path)
    raw = output.read_bytes()
    assert builder.prepare(path) == first and output.read_bytes() == raw


@pytest.mark.parametrize("change", ["role", "s4", "seed", "counts", "missing_role", "backdate"])
def test_invalid_role_protocol_fixed_s4_seed_and_selection_metadata_refuse(builder, inputs, change):
    path, output, request = inputs
    if change == "role":
        request["roles"]["teacher"] = request["roles"]["bm25_B"]
    elif change == "s4":
        request["roles"]["fix"] = "A/L5-lambdamart-s2"
    elif change == "seed":
        request["selected_seeds"]["distilled"] = 2
    elif change == "counts":
        request["dev_trial_counts"]["teacher"] = 0
    elif change == "missing_role":
        del request["roles"]["final_pipeline"]
    else:
        request["frozen_utc"] = "2020-01-01T00:00:00Z"
    path.write_text(json.dumps(request))
    with pytest.raises((ValueError, TypeError)):
        builder.prepare(path)
    assert not output.exists() and sealing.ledger_entries() == []


def test_existing_different_freeze_and_any_final_family_read_refuse(builder, inputs):
    path, output, request = inputs
    builder.prepare(path)
    original = output.read_bytes()
    request["operating_choice"]["rule"] = "changed after freeze"
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="different frozen"):
        builder.prepare(path)
    assert output.read_bytes() == original
    config.ledger_path().write_text(
        json.dumps({"purpose": "family2", "kind": "family_read"}) + "\n"
    )
    with pytest.raises(PermissionError, match="family"):
        builder.prepare(path, output=output.parent / "later.yaml")


def test_tampered_test_bytes_sidecar_and_evidence_refuse_before_publication(builder, inputs):
    path, output, request = inputs
    key = request["roles"]["teacher"]
    protocol, name = key.split("/")
    sidecar = runs.run_path(protocol, "test", name).with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    meta["sha256"] = "wrong"
    sidecar.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="sidecar|hash"):
        builder.prepare(path)
    assert not output.exists() and sealing.ledger_entries() == []


def test_input_mutation_during_verified_family_validation_is_not_frozen(
    builder, inputs, monkeypatch
):
    path, output, request = inputs
    original = confirmatory._sources

    def mutate(family, known_ids):
        result = original(family, known_ids)
        evidence = Path(request["evidence"]["selection"]["path"])
        evidence.write_text('{"mutated":"after verified read"}')
        return result

    monkeypatch.setattr(confirmatory, "_sources", mutate)
    with pytest.raises(ValueError, match="changed"):
        builder.prepare(path)
    assert not output.exists()


def test_nonpositive_teacher_gain_cannot_manufacture_positive_margin(builder, inputs):
    path, output, request = inputs
    protocol, name = request["roles"]["teacher"].split("/")
    bm25 = runs.run_path("A", "dev", "L1-bm25-tuned")
    frame = pl.read_parquet(bm25)
    runs.write_run(frame, protocol=protocol, split="dev", system=name)
    with pytest.raises(ValueError, match="positive teacher"):
        builder.prepare(path)
    assert not output.exists()


def test_archived_configuration_and_evidence_are_exact_and_checked_on_replay(builder, inputs):
    path, output, _ = inputs
    spec = builder.prepare(path)
    for entry in spec["input_provenance"]["archives"].values():
        assert Path(entry["archive"]).read_bytes() == Path(entry["source"]).read_bytes()
        assert runs._sha256(Path(entry["archive"])) == entry["sha256"]
    archived = Path(spec["input_provenance"]["archives"]["config"]["archive"])
    archived.write_text("tampered archive")
    frozen = output.read_bytes()
    with pytest.raises(ValueError, match="archive"):
        builder.prepare(path)
    assert output.read_bytes() == frozen


@pytest.mark.parametrize("role", ["teacher", "final_pipeline"])
def test_test_model_provenance_must_match_the_dev_selected_artifact(builder, inputs, role):
    path, output, request = inputs
    protocol, system = request["roles"][role].split("/")
    sidecar = runs.run_path(protocol, "test", system).with_suffix(".json")
    metadata = json.loads(sidecar.read_text())
    if role == "teacher":
        metadata["model_ids"]["training_fingerprint"] = "other checkpoint"
    else:
        metadata["config"]["bundle_id"] = "another serving bundle"
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="model|provenance"):
        builder.prepare(path)
    assert not output.exists()


def test_evidence_hash_mismatch_and_reserved_config_label_refuse(builder, inputs):
    path, output, request = inputs
    request["evidence"]["selection"]["sha256"] = "0" * 64
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="evidence"):
        builder.prepare(path)
    request["evidence"] = {"config": request["evidence"]["selection"]}
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="evidence"):
        builder.prepare(path)
    assert not output.exists()


def test_compression_with_different_inference_length_is_not_frozen(builder, inputs):
    path, output, request = inputs
    protocol, system = request["roles"]["int8_student"].split("/")
    sidecar = runs.run_path(protocol, "dev", system).with_suffix(".json")
    metadata = json.loads(sidecar.read_text())
    metadata["config"]["batch_size"] = 50
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="batching|length"):
        builder.prepare(path)
    assert not output.exists()


def test_learned_dense_role_cannot_be_replaced_by_a_hybrid_or_bm25_run(builder, inputs):
    path, output, request = inputs
    request["roles"]["finetuned_dense"] = request["roles"]["bm25_B"]
    request["selected_seeds"]["finetuned_dense"] = None
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="DENSE|dense"):
        builder.prepare(path)
    assert not output.exists()


@pytest.fixture
def student_sidecars(inputs):
    _, _, request = inputs
    sidecars = {}
    for key in set(request["roles"].values()):
        protocol, name = key.split("/")
        sidecars[key] = json.loads(
            runs.run_path(protocol, "dev", name).with_suffix(".json").read_text()
        )
    return request, sidecars


@pytest.mark.parametrize(
    "field,value",
    [
        ("source", {"identity": "another pretrained checkpoint"}),
        ("loss", "gain-mse"),
        ("loss", "binary-bce"),
        ("loss", "class-ce"),
        ("lr", 1e-4),
        ("weight_decay", 0.02),
        ("batch_size_soft_cap", 16),
        ("classifier_initialization", "fresh normal head for all target ablations"),
        ("stop_at", 11),
        ("temperature", 1.0),
        ("code_sha256", "another trainer"),
    ],
)
def test_mismatched_margin_control_recipe_is_refused(builder, student_sidecars, field, value):
    request, sidecars = student_sidecars
    twin = sidecars[request["roles"]["label_twin"]]
    twin["config"]["training"][field] = value
    twin["model_ids"]["training_fingerprint"] = hashlib.sha256(
        json.dumps(twin["config"]["training"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(ValueError, match="matched|margin|recipe"):
        builder._student_contracts(request["roles"], sidecars)


def test_same_wrong_ablation_loss_in_both_arms_is_not_the_margin_control(builder, student_sidecars):
    request, sidecars = student_sidecars
    for role in ("distilled", "label_twin"):
        sidecar = sidecars[request["roles"][role]]
        sidecar["config"]["training"]["loss"] = "gain-mse"
        sidecar["model_ids"]["training_fingerprint"] = hashlib.sha256(
            json.dumps(
                sidecar["config"]["training"], sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
    with pytest.raises(ValueError, match="margin"):
        builder._student_contracts(request["roles"], sidecars)


def test_quantization_pair_from_another_training_fingerprint_cannot_be_served(
    builder, student_sidecars
):
    request, sidecars = student_sidecars
    import copy

    served = "A/L7-distilled-s1-another-checkpoint-onnx-l32-b10-fp32"
    request["roles"]["served"] = served
    sidecars[served] = copy.deepcopy(sidecars[request["roles"]["fp32_student"]])
    sidecars[served]["model_ids"]["training_fingerprint"] = "another actual checkpoint"
    with pytest.raises(ValueError, match="served|fingerprint|checkpoint"):
        builder._student_contracts(request["roles"], sidecars)


def test_old_median_seed_input_name_and_non_l7_served_role_are_refused(builder, inputs):
    _, _, request = inputs
    old = dict(request)
    old["median_seeds"] = old.pop("selected_seeds")
    with pytest.raises(ValueError, match="selected_seeds"):
        builder._request(json.dumps(old))
    request["roles"]["served"] = request["roles"]["readme"]
    with pytest.raises(ValueError, match="rung|served"):
        builder._request(json.dumps(request))


def test_served_must_be_exactly_one_actual_compression_operating_point(builder, inputs):
    _, _, request = inputs
    request["roles"]["served"] = request["roles"]["distilled"]
    with pytest.raises(ValueError, match="served"):
        builder._request(json.dumps(request))


def test_matched_control_uses_same_distilled_seed_and_records_explicit_rule(builder, inputs):
    path, _, request = inputs
    spec = builder.prepare(path)
    assert "selected_seeds" in spec["selection"] and "median_seeds" not in spec["selection"]
    assert "SAME S" in spec["selection"]["seed_rule"]
    assert "own median" in spec["selection"]["seed_rule"]
    request["roles"]["label_twin"] = request["roles"]["label_twin"].replace("-s1-", "-s2-")
    request["selected_seeds"]["label_twin"] = 2
    with pytest.raises(ValueError, match="matched selected seeds"):
        builder._request(json.dumps(request))


def test_only_intentional_recipe_differences_are_allowed(builder, student_sidecars):
    request, sidecars = student_sidecars
    twin = sidecars[request["roles"]["label_twin"]]
    twin["config"]["training"].update(experiment="another matched namespace", alpha=0, teacher=None)
    twin["model_ids"]["training_fingerprint"] = hashlib.sha256(
        json.dumps(twin["config"]["training"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    builder._student_contracts(request["roles"], sidecars)
    twin["config"]["training"]["unregistered_shared_parameter"] = "extra"
    twin["model_ids"]["training_fingerprint"] = hashlib.sha256(
        json.dumps(twin["config"]["training"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    with pytest.raises(ValueError, match="matched MarginMSE recipe"):
        builder._student_contracts(request["roles"], sidecars)


def test_label_fallback_can_have_another_seed_and_length_with_its_own_compression_pair(
    builder, student_sidecars
):
    import copy

    request, sidecars = student_sidecars
    fallback = copy.deepcopy(sidecars[request["roles"]["label_twin"]])
    fallback["config"]["training"]["seed"] = 2
    fallback["config"]["batch_size"] = 10
    fallback["model_ids"]["training_fingerprint"] = hashlib.sha256(
        json.dumps(fallback["config"]["training"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    for role, precision in (("fp32_student", "fp32"), ("int8_student", "int8")):
        key = f"A/L7-label-twin-s2-original-hybrid-aug-onnx-l32-b10-{precision}"
        request["roles"][role] = key
        request["selected_seeds"][role] = 2
        sidecars[key] = copy.deepcopy(fallback)
        sidecars[key]["config"]["quantized"] = precision == "int8"
    request["roles"]["served"] = request["roles"]["fp32_student"]
    request["selected_seeds"]["served"] = 2
    with pytest.raises(ValueError, match="fallback"):
        builder._request(json.dumps(request))
    request["operating_choice"]["fallback_reason"] = (
        "synthetic dev result selected the label arm; final review pending"
    )
    builder._request(json.dumps(request))
    builder._student_contracts(
        request["roles"], sidecars, operating_choice=request["operating_choice"]
    )


def test_compression_fingerprints_must_agree_with_exact_recorded_recipes(builder, student_sidecars):
    request, sidecars = student_sidecars
    sidecars[request["roles"]["int8_student"]]["model_ids"]["training_fingerprint"] = (
        "another fingerprint"
    )
    with pytest.raises(ValueError, match="fingerprint"):
        builder._student_contracts(request["roles"], sidecars)


def _extra_run(request, *, name="L0-reference", protocol="A", family="family1"):
    for split in ("dev", "test"):
        frame = pl.read_parquet(runs.run_path("A", split, request["roles"]["bm25_A"].split("/")[1]))
        if protocol == "B":
            frame = frame.with_columns(
                rank=pl.when(pl.col("product_id").str.ends_with("E")).then(1).otherwise(2)
            )
        runs.write_run(
            frame,
            protocol=protocol,
            split=split,
            system=name,
            meta={"model_ids": {"source": "synthetic fixed reference"}},
        )
    entry = {
        "family": family,
        "system": f"{protocol}/{name}",
        "selected_seed": None,
        "dev_trials": 1,
    }
    request["descriptive_runs"].append(entry)
    return entry


def test_extra_references_are_in_joint_freeze_without_adding_hypotheses(builder, inputs):
    path, _, request = inputs
    extra = _extra_run(request)
    pipeline = _extra_run(request, name="B-fixed-v1-pipeline", protocol="B", family="family2")
    path.write_text(json.dumps(request))
    spec = builder.prepare(path)
    assert extra["system"] in spec["families"]["family1"]["run_hashes"]
    assert pipeline["system"] in spec["families"]["family2"]["run_hashes"]
    assert spec["development"]["systems"][extra["system"]]["metrics"]["ndcg"] >= 0
    assert spec["selection"]["descriptive_runs"] == request["descriptive_runs"]
    assert spec["development"]["systems"][pipeline["system"]]["descriptive_selections"] == [
        pipeline
    ]
    assert len(spec["families"]["family1"]["comparisons"]) == 8
    assert len(spec["families"]["family2"]["comparisons"]) == 2


@pytest.mark.parametrize("change", ["missing", "bytes", "provenance"])
def test_incomplete_or_changed_extra_reference_is_refused(builder, inputs, change):
    path, output, request = inputs
    entry = _extra_run(request)
    target = runs.run_path("A", "test", entry["system"].split("/")[1])
    if change == "missing":
        target.unlink()
    elif change == "bytes":
        pl.read_parquet(target).with_columns(score=pl.lit(22.0)).write_parquet(target)
    else:
        sidecar = target.with_suffix(".json")
        metadata = json.loads(sidecar.read_text())
        metadata["model_ids"]["source"] = "another model"
        sidecar.write_text(json.dumps(metadata))
    path.write_text(json.dumps(request))
    with pytest.raises((ValueError, FileNotFoundError)):
        builder.prepare(path)
    assert not output.exists()


@pytest.mark.parametrize("change", ["family", "system", "seed", "trials", "duplicate"])
def test_descriptive_run_metadata_and_duplicates_are_strict(builder, inputs, change):
    _, _, request = inputs
    entry = _extra_run(request)
    if change == "family":
        entry["family"] = "family3"
    elif change == "system":
        entry["system"] = "A/../unsafe"
    elif change == "seed":
        entry["selected_seed"] = 2
    elif change == "trials":
        entry["dev_trials"] = True
    else:
        request["descriptive_runs"].append(dict(entry))
    with pytest.raises(ValueError, match="descriptive"):
        builder._request(json.dumps(request))
