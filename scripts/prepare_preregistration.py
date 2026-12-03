"""Prepare the fixed prospective registration; never commit it or execute a family read.

Input is a local JSON role map plus operating/seed/trial/evidence metadata. All metrics use
verified dev run bytes and dev judgments. Test candidates and query text are label-free.
See docs/study/prepare_preregistration.md. Agent-written, 2026-10-30.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from filelock import FileLock

from esci_search import config, confirmatory, evaluator, reporting, runs, sealing, text

ROLE_PROTOCOLS = {
    **dict.fromkeys(
        (
            "served",
            "teacher",
            "best_l3",
            "readme",
            "distilled",
            "label_twin",
            "fp32_student",
            "int8_student",
            "bm25_A",
            "fix",
            "no_fix",
        ),
        "A",
    ),
    **dict.fromkeys(("fused", "bm25_B", "finetuned_dense", "base_dense", "final_pipeline"), "B"),
}
INPUT_FIELDS = {
    "roles",
    "operating_choice",
    "selected_seeds",
    "dev_trial_counts",
    "evidence",
    "descriptive_runs",
}
SEED_RULE = (
    "Primary augmented distilled: the three-seed median of unrounded corrected-linear dev "
    "full-list nDCG (sort by value, then seed; take the middle), denoted S. F1.6 uses the "
    "matched MarginMSE label twin at the SAME S, regardless of that twin's own median. "
    "The FP32/int8 pair uses the actual served checkpoint's seed, inference length, batch "
    "size and score tag; served is exactly one member of that pair. A dev-selected label "
    "fallback remains permitted only with a recorded reason and final semantic review."
)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(raw):
    def constant(value):
        raise ValueError(f"nonfinite JSON value: {value}")

    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key: {key}")
            out[key] = value
        return out

    return json.loads(raw, parse_constant=constant, object_pairs_hook=unique)


class Snapshot:
    """Hash large inputs without retaining bytes; parse small JSON from captured buffers."""

    def __init__(self):
        self.hashes = {}

    def note(self, path, digest):
        path = Path(path).resolve()
        if path in self.hashes and self.hashes[path] != digest:
            raise ValueError(f"input changed between reads: {path}")
        self.hashes[path] = digest
        return digest

    def pin(self, path):
        return self.note(path, runs._sha256(Path(path)))

    def capture(self, path):
        raw = Path(path).read_bytes()
        self.note(path, _sha(raw))
        return raw

    def check(self):
        for path, expected in self.hashes.items():
            if runs._sha256(path) != expected:
                raise ValueError(f"prospective input changed during preparation: {path}")


def _request(raw):
    request = _json(raw)
    if not isinstance(request, dict) or set(request) != INPUT_FIELDS:
        raise ValueError(
            "input requires exactly roles/operating_choice/selected_seeds/dev_trial_counts/evidence/descriptive_runs; no backdating"
        )
    roles = request["roles"]
    if not isinstance(roles, dict) or set(roles) != set(ROLE_PROTOCOLS):
        raise ValueError("all and only the16 fixed roles are required")
    for role, protocol in ROLE_PROTOCOLS.items():
        if not isinstance(roles[role], str) or not re.fullmatch(
            rf"{protocol}/[A-Za-z0-9][A-Za-z0-9_.-]*", roles[role]
        ):
            raise ValueError(f"{role} must name a safe Protocol-{protocol} system")
    fixed = {
        "bm25_A": "A/L1-bm25-tuned",
        "bm25_B": "B/B-bm25",
        "fix": "A/L5-lambdamart-s1",
        "no_fix": "A/L5-lambdamart-noneg-s1",
    }
    if any(roles[key] != value for key, value in fixed.items()):
        raise ValueError("tuned BM25 and matched S4seed1 systems have fixed canonical names")
    prefixes = {
        "served": "A/L7-",
        "teacher": "A/L6-",
        "best_l3": "A/L3-",
        "readme": "A/L4-readme-s",
        "distilled": "A/L7-distilled-s",
        "label_twin": "A/L7-label-twin-s",
    }
    if any(not roles[key].startswith(prefix) for key, prefix in prefixes.items()):
        raise ValueError(
            "teacher/bestL3/README/matched student roles must identify their intended rungs"
        )
    if (
        not roles["finetuned_dense"].startswith("B/B-trained-dense-")
        or roles["base_dense"] != "B/B-dense"
    ):
        raise ValueError(
            "F2 requires learned DENSE versus the frozen zero-shot dense system, not fusion"
        )
    if any(not roles[role].startswith("A/L7-") for role in ("fp32_student", "int8_student")):
        raise ValueError("compression roles must identify L7 student runs")
    if roles["served"] not in {roles["fp32_student"], roles["int8_student"]}:
        raise ValueError("served must be exactly the selected FP32 or int8 student run")
    if not isinstance(request["operating_choice"], dict) or not request["operating_choice"]:
        raise ValueError("explicit nonempty operating-choice metadata is required")
    if roles["served"].startswith("A/L7-label-twin-") and not (
        isinstance(request["operating_choice"].get("fallback_reason"), str)
        and request["operating_choice"]["fallback_reason"].strip()
    ):
        raise ValueError("served label fallback requires an explicit fallback_reason")
    for field in ("selected_seeds", "dev_trial_counts"):
        if not isinstance(request[field], dict) or set(request[field]) != set(roles):
            raise ValueError(f"{field} must cover every fixed role")
    for role, system in roles.items():
        count, seed = request["dev_trial_counts"][role], request["selected_seeds"][role]
        if type(count) is not int or count < 1:
            raise ValueError("dev trial counts must be positive integers")
        if seed is not None and (type(seed) is not int or seed not in (1, 2, 3)):
            raise ValueError("selected seed must be1/2/3 or explicit null for an unseeded system")
        parsed = reporting.parse_system(system.split("/")[1]).seed
        if parsed != seed:
            raise ValueError(f"selected seed does not match frozen system name: {role}")
    for a, b in (
        ("distilled", "label_twin"),
        ("served", "fp32_student"),
        ("served", "int8_student"),
    ):
        if (
            request["selected_seeds"][a] is None
            or request["selected_seeds"][a] != request["selected_seeds"][b]
        ):
            raise ValueError(
                "matched twin and quantization contrasts require matched selected seeds"
            )
    extras = request["descriptive_runs"]
    if not isinstance(extras, list):
        raise TypeError("descriptive_runs must be an explicit list (empty is permitted)")
    seen = set()
    for entry in extras:
        if not isinstance(entry, dict) or set(entry) != {
            "family",
            "system",
            "selected_seed",
            "dev_trials",
        }:
            raise ValueError("descriptive runs require family/system/selected_seed/dev_trials")
        family, system, seed, trials = (
            entry[k] for k in ("family", "system", "selected_seed", "dev_trials")
        )
        if (
            family not in {"family1", "family2"}
            or not isinstance(system, str)
            or not re.fullmatch(r"[AB]/[A-Za-z0-9][A-Za-z0-9_.-]*", system)
        ):
            raise ValueError("descriptive runs need an existing family and safe qualified system")
        if (
            type(trials) is not int
            or trials < 1
            or (seed is not None and (type(seed) is not int or seed not in (1, 2, 3)))
            or reporting.parse_system(system.split("/")[1]).seed != seed
        ):
            raise ValueError("descriptive selected seed/count must match a valid fixed system")
        if (family, system) in seen:
            raise ValueError("duplicate descriptive run entry in the same family")
        seen.add((family, system))
    if not isinstance(request["evidence"], dict) or not request["evidence"]:
        raise ValueError("selection evidence files and their expected checksums are required")
    for label, evidence in request["evidence"].items():
        if (
            label == "config"
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", label)
            or not isinstance(evidence, dict)
            or set(evidence) != {"path", "sha256"}
            or not isinstance(evidence["path"], str)
            or not re.fullmatch(r"[a-f0-9]{64}", evidence["sha256"])
        ):
            raise ValueError("evidence must map safe labels to local path/exact SHA256 objects")
    return request


def _population(split, raw):
    """Projection before collection avoids decoding train/test label fields for query selection."""
    scan = pl.scan_parquet(io.BytesIO(raw))
    if split != "test":
        scan = scan.filter(pl.col("role") == split)
    frame = (
        scan.select("query_id", "query", "query_norm", "source").unique().sort("query_id").collect()
    )
    if (
        frame.height != frame["query_id"].n_unique()
        or frame.select(pl.any_horizontal(pl.all().is_null()).any()).item()
    ):
        raise ValueError("query IDs must uniquely identify nonnull query/normalization/source rows")
    return frame


def _verified_run(key, split, population, snapshot):
    protocol, name = key.split("/")
    path = runs.run_path(protocol, split, name)
    expected = snapshot.pin(path)
    metadata = _json(snapshot.capture(path.with_suffix(".json")))
    frame, observed = reporting.read_run_bytes(path)
    if expected != observed or metadata.get("sha256") != observed:
        raise ValueError(f"run/sidecar hash mismatch: {split}/{key}")
    if any(
        metadata.get(k) != v
        for k, v in {
            "protocol": protocol,
            "split": split,
            "system": name,
            "n_rows": frame.height,
            "n_queries": frame["query_id"].n_unique(),
        }.items()
    ):
        raise ValueError(f"run sidecar identity/count mismatch: {split}/{key}")
    runs._validate(frame, protocol, split)
    if not set(frame["query_id"].to_list()) <= set(population["query_id"].to_list()):
        raise ValueError(f"run includes unknown {split} queries: {key}")
    if protocol == "B":
        if frame.height == 0:
            raise ValueError("an entirely empty catalog run cannot be frozen")
        groups = frame.sort("query_id", "rank").group_by("query_id").agg(pl.col("rank"))
        if any(ranks != list(range(1, len(ranks) + 1)) for ranks in groups["rank"].to_list()):
            raise ValueError("catalog ranks must be contiguous")
        if "query_ids" in metadata:
            ids = metadata["query_ids"]
            empty = metadata.get("empty_query_ids", [])
            complete = metadata.get("complete") is True
            paired = re.fullmatch(r"B-train-b-ltr-([a-f0-9]{20})-s([123])", name)
            if (
                paired
                and metadata.get("rung") == "L5-train-B"
                and "complete" not in metadata
                and "empty_query_ids" not in metadata
            ):
                # The stock Train-B writer publishes these equivalent census fields after
                # all score shards pass its checks. Verify the census against numeric rows.
                pairing = metadata.get("config", {}).get("pairing_identity", "")
                empty = metadata.get("empty_queries")
                complete = (
                    isinstance(pairing, str)
                    and re.fullmatch(r"[a-f0-9]{64}", pairing) is not None
                    and pairing[:20] == paired[1]
                    and type(metadata.get("seed")) is int
                    and metadata.get("seed") == int(paired[2])
                    and type(metadata.get("query_population")) is int
                    and metadata.get("query_population") == population.height
                    and metadata.get("labels_used_for_predictions") is False
                )
            if (
                not complete
                or not isinstance(ids, list)
                or not isinstance(empty, list)
                or any(type(value) is not int for value in ids + empty)
                or len(ids) != len(set(ids))
                or len(empty) != len(set(empty))
                or set(ids) != set(population["query_id"])
                or set(frame["query_id"]) | set(empty) != set(ids)
                or set(frame["query_id"]) & set(empty)
            ):
                raise ValueError("catalog producer population/empty-query proof is incomplete")
    return (
        frame,
        metadata,
        {
            "run_sha256": observed,
            "sidecar_sha256": snapshot.hashes[path.with_suffix(".json").resolve()],
        },
    )


def _training_contract(metadata):
    recipe = metadata["config"]["training"]
    fingerprint = _sha(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode())
    if metadata["model_ids"].get("training_fingerprint") != fingerprint:
        raise ValueError("student recipe fingerprint is not the scored training checkpoint")
    return recipe, fingerprint


def _student_contracts(roles, sidecars, *, operating_choice=None):
    """Use recorded scoring/training contracts, without loading weights or tokenizers."""
    distilled, twin = (
        _training_contract(sidecars[roles[r]])[0] for r in ("distilled", "label_twin")
    )
    matched = (
        "seed",
        "source",
        "batch_size_soft_cap",
        "lr",
        "weight_decay",
        "temperature",
        "template",
        "max_length",
        "epochs",
        "candidate_pool",
        "pairs_sha256",
        "texts_sha256",
        "batch_order_sha256",
        "loss",
        "classifier_initialization",
        "stop_at",
        "smoke",
        "code_sha256",
    )
    excluded = {"variant", "teacher", "alpha", "experiment"}
    shared_distilled = {k: v for k, v in distilled.items() if k not in excluded}
    shared_twin = {k: v for k, v in twin.items() if k not in excluded}
    if any(k not in distilled or k not in twin for k in matched) or shared_distilled != shared_twin:
        raise ValueError(
            "matched MarginMSE recipe must share initial source, data, optimizer, head and full schedule"
        )
    fixed = {
        "loss": "margin-mse",
        "classifier_initialization": "same pretrained scalar head for matched arms",
        "batch_size_soft_cap": 32,
        "lr": 2e-5,
        "weight_decay": 0.01,
        "temperature": 2.0,
        "max_length": 64,
        "epochs": 1,
        "smoke": False,
    }
    if (
        any(distilled.get(k) != v or twin.get(k) != v for k, v in fixed.items())
        or distilled.get("variant") != "distilled"
        or twin.get("variant") != "label"
        or type(distilled["stop_at"]) is not int
        or distilled["stop_at"] < 1
    ):
        raise ValueError(
            "matched margin-mse controls require the full fixed pretrained-head recipe"
        )
    if roles["served"] not in {roles["fp32_student"], roles["int8_student"]}:
        raise ValueError("served must be exactly one actual FP32/int8 operating-point run")
    served_recipe, served_fingerprint = _training_contract(sidecars[roles["served"]])
    if served_recipe.get("variant") not in {"distilled", "label"}:
        raise ValueError("served must be a recorded L7 distilled or label checkpoint")
    if served_recipe["variant"] == "label" and not (
        isinstance((operating_choice or {}).get("fallback_reason"), str)
        and operating_choice["fallback_reason"].strip()
    ):
        raise ValueError("served label fallback requires its dev selection reason")
    fp, quantized = (sidecars[roles[r]] for r in ("fp32_student", "int8_student"))
    fp_recipe, fp_fingerprint = _training_contract(fp)
    quant_recipe, quant_fingerprint = _training_contract(quantized)
    if (
        fp["config"].get("quantized") is not False
        or quantized["config"].get("quantized") is not True
        or fp_recipe != quant_recipe
        or fp_fingerprint != quant_fingerprint
        or fp_fingerprint != served_fingerprint
    ):
        raise ValueError("FP32/int8 must score the same trained checkpoint with explicit precision")
    pattern = r"(.+)-onnx-l(32|64|128)-b([1-9][0-9]*)-(fp32|int8)(.*)"
    a, b = (re.fullmatch(pattern, roles[r].split("/")[1]) for r in ("fp32_student", "int8_student"))
    if (
        a is None
        or b is None
        or a[4] != "fp32"
        or b[4] != "int8"
        or (a[1], a[2], a[3], a[5]) != (b[1], b[2], b[3], b[5])
        or fp["config"]["batch_size"] != quantized["config"]["batch_size"]
        or fp["config"]["batch_size"] != int(a[3])
    ):
        raise ValueError(
            "FP32/int8 exports require the same ONNX inference length, batching and score tag"
        )


def _model_provenance(metadata):
    stable = {key: metadata[key] for key in ("rung", "seed", "model_ids") if key in metadata}
    scoring = metadata.get("config", {})
    stable["scoring"] = {
        key: scoring[key]
        for key in (
            "training",
            "batch_size",
            "quantized",
            "template",
            "max_length",
            "k1",
            "b",
            "field_weights",
            "encoder_contract",
            "model_sha256",
            "training_fingerprint",
            "bundle_id",
            "bundle_manifest_sha256",
            "runtime_identity",
            "batching",
            "score_scope",
            "threads",
        )
        if key in scoring
    }
    return stable


def _comparison(
    identifier, a, b, metric="ndcg", test="two_sided", *, margin=0.0, higher=True, query_ids=None
):
    row = {
        "id": identifier,
        "a": a,
        "b": b,
        "metric": metric,
        "test": test,
        "margin": margin,
        "higher_is_better": higher,
    }
    if metric == "dcg@10_lower":
        row["corroborating_metrics"] = ["dcg@10_upper"]
    if query_ids is not None:
        row["query_ids"] = query_ids
    return row


def _families(roles, margins, slices):
    r, m = roles, margins
    primary = [
        _comparison("F1.1", r["served"], r["bm25_A"], "irrelevant@4", "superiority", higher=False),
        _comparison("F1.2", r["served"], r["bm25_A"], test="superiority"),
        _comparison("F1.3", r["teacher"], r["best_l3"], test="superiority"),
        _comparison("F1.4", r["served"], r["teacher"], test="noninferiority", margin=m["total"]),
        _comparison("F1.5", r["served"], r["readme"], test="noninferiority", margin=m["total"]),
        _comparison("F1.6", r["distilled"], r["label_twin"]),
        _comparison("F1.7", r["int8_student"], r["fp32_student"], test="tost", margin=m["int8"]),
        _comparison("F1.8", r["fused"], r["bm25_B"], "dcg@10_lower"),
    ]
    secondary = [
        _comparison(
            f"S{i}",
            r["served"],
            r["bm25_A"],
            test="noninferiority",
            margin=m["total"],
            query_ids=slices[label],
        )
        for i, label in enumerate(("negation", "parse_pattern", "behavioral"), 1)
    ]
    secondary.append(
        _comparison(
            "S4",
            r["fix"],
            r["no_fix"],
            "violation@1",
            "superiority",
            higher=False,
            query_ids=slices["checkable_negation"],
        )
    )
    return {
        "family1": {
            "alpha": 0.05,
            "comparisons": primary,
            "secondary_slices": {"alpha": 0.05, "comparisons": secondary},
            "retained_gain": {
                "metric": "ndcg",
                "student": r["served"],
                "teacher": r["teacher"],
                "baseline": r["bm25_A"],
            },
        },
        "family2": {
            "alpha": 0.05,
            "comparisons": [
                _comparison("F2.1", r["finetuned_dense"], r["base_dense"], "dcg@10_lower"),
                _comparison("F2.2", r["final_pipeline"], r["bm25_B"], "dcg@10_lower"),
            ],
        },
    }


def _slice_flags(population):
    return population.with_columns(
        pl.Series("negation", [bool(text.negations(q)) for q in population["query"]]),
        pl.Series(
            "negation_checkable", [bool(text.checkable_terms(q)) for q in population["query"]]
        ),
    )


def _slice_ids(population, primary):
    flags = _slice_flags(population).filter(pl.col("query_id").is_in(primary))
    ids = {
        "negation": flags.filter("negation")["query_id"].to_list(),
        "parse_pattern": flags.filter(pl.col("source") == "parse_pattern")["query_id"].to_list(),
        "behavioral": flags.filter(pl.col("source") == "behavioral")["query_id"].to_list(),
        "checkable_negation": flags.filter("negation_checkable")["query_id"].to_list(),
    }
    for label, values in ids.items():
        selected = population.filter(pl.col("query_id").is_in(values))
        if (
            len(values) != len(set(values))
            or selected.height != len(values)
            or selected["query_norm"].n_unique() < 2
        ):
            raise ValueError(f"secondary slice needs at least two primary query clusters: {label}")
        ids[label] = sorted(values)
    return ids


def _development(
    roles, populations, qrels, clusters, snapshot, *, operating_choice, additional_runs=()
):
    values, systems, sidecars = {}, {}, {}
    for key in sorted(set(roles.values()) | set(additional_runs)):
        frame, sidecar, hashes = _verified_run(key, "dev", populations, snapshot)
        sidecars[key] = sidecar
        protocol = key.split("/")[0]
        per_query = (
            evaluator.evaluate_frame(frame, qrels)
            if protocol == "A"
            else evaluator.evaluate_retrieval(frame, qrels, clusters=clusters)
        )
        entry = {
            "metrics": evaluator.aggregate(per_query),
            "model_provenance": _model_provenance(sidecar),
            **hashes,
        }
        if protocol == "A":
            entry["gain_tables"] = {
                table: evaluator.aggregate(
                    evaluator.evaluate_frame(frame, qrels, gains=evaluator.GAINS[table])
                )
                for table in reporting.TABLES
            }
        else:
            entry["plain_product_metrics"] = evaluator.aggregate(
                evaluator.evaluate_retrieval(frame, qrels)
            )
        values[key], systems[key] = per_query, entry
    for role in ("fix", "no_fix"):
        key = roles[role]
        flags = text.negation_violations(
            _verified_run(key, "dev", populations, snapshot)[0], "dev", template="tbc", k=1
        )
        values[key] = values[key].join(
            flags.select("query_id", pl.col("flagged@1").alias("violation@1")),
            on="query_id",
            how="left",
            validate="1:1",
        )
        systems[key]["metrics"]["violation@1"] = float(flags["flagged@1"].mean())
    _student_contracts(roles, sidecars, operating_choice=operating_choice)
    return values, systems


def _dev_comparisons(families, values, population, n_primary):
    flags = _slice_flags(population)
    selectors = {
        "S1": flags.filter("negation"),
        "S2": flags.filter(pl.col("source") == "parse_pattern"),
        "S3": flags.filter(pl.col("source") == "behavioral"),
        "S4": flags.filter("negation_checkable"),
    }
    for family in families.values():
        for block in (family, family.get("secondary_slices")):
            if block is None:
                continue
            for row in block["comparisons"]:
                metric = row["metric"]
                paired = (
                    values[row["a"]]
                    .select("query_id", pl.col(metric).alias("a"))
                    .join(
                        values[row["b"]].select("query_id", pl.col(metric).alias("b")),
                        on="query_id",
                        validate="1:1",
                    )
                    .join(
                        population.select("query_id", "query_norm"), on="query_id", validate="1:1"
                    )
                )
                if row["id"] in selectors:
                    paired = paired.filter(
                        pl.col("query_id").is_in(selectors[row["id"]]["query_id"].implode())
                    )
                differences = (paired["a"] - paired["b"]).to_numpy().astype(float)
                power = reporting.power_row(
                    differences,
                    paired["query_norm"].to_numpy(),
                    n_test=len(row.get("query_ids", [])) or n_primary,
                    ms=(len(block["comparisons"]),),
                    alpha=0.05,
                )
                row["development_difference"] = power["mean_diff"]
                row["development_power"] = power


def _unread():
    if any(
        row.get("purpose") in sealing.FAMILIES or row.get("kind") == "family_read"
        for row in sealing.ledger_entries()
    ):
        raise PermissionError(
            "a final family has already been read; no prospective registration may be created"
        )


def prepare(input_path, *, output=None):
    """Build one joint prospective artifact under the same lock as final family reads."""
    ledger = config.ledger_path()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ledger) + ".lock", timeout=0):
        _unread()
        return _prepare(Path(input_path).resolve(), Path(output or config.prereg_path()).resolve())


def _prepare(input_path, output):
    if output.suffix.lower() not in {".yaml", ".yml", ".json"}:
        raise ValueError("registration output must be a JSON/YAML path")
    snapshot = Snapshot()
    raw = snapshot.capture(input_path)
    request = _request(raw)
    evidence = {}
    for label, entry in request["evidence"].items():
        path = Path(entry["path"]).expanduser()
        path = path if path.is_absolute() else input_path.parent / path
        captured = snapshot.capture(path)
        _json(captured)
        if _sha(captured) != entry["sha256"]:
            raise ValueError(f"selection evidence hash mismatch: {label}")
        evidence[label] = (path.resolve(), captured)
    paths = confirmatory.auxiliary_input_paths()
    auxiliary = {name: snapshot.pin(path) for name, path in paths.items()}
    train_dev_path = config.prepared_dir() / "us_train_dev.parquet"
    train_dev_raw = snapshot.capture(train_dev_path)
    test_raw = snapshot.capture(paths["test_candidates"])
    for name, expected in confirmatory.analysis_identity().items():
        if snapshot.pin(Path(confirmatory.__file__).parent / name) != expected:
            raise ValueError("analysis source changed during identity capture")
    snapshot.pin(Path(__file__))
    if output in snapshot.hashes:
        raise ValueError("output cannot replace a prospective input")
    train, dev = (_population(split, train_dev_raw) for split in ("train", "dev"))
    population = _population("test", test_raw)
    # Query selection never projects labels. Only dev rows enter the judgment projection.
    qrels = (
        pl.scan_parquet(io.BytesIO(train_dev_raw))
        .filter(pl.col("role") == "dev")
        .select("query_id", "product_id", "esci_label")
        .collect()
    )
    del train_dev_raw, test_raw
    primary = population.filter(~pl.col("query_norm").is_in(train["query_norm"].unique().implode()))
    if primary["query_norm"].n_unique() < 2:
        raise ValueError("primary unseen-query population needs at least two normalized clusters")
    primary_ids = primary["query_id"].to_list()
    slices = _slice_ids(population, primary_ids)
    shell = {
        "catalog_cluster_credit": True,
        "descriptive_clustered_protocol_a": True,
        "auxiliary_input_hashes": auxiliary,
    }
    clusters = confirmatory._duplicate_map(shell)
    extra_systems = {entry["system"] for entry in request["descriptive_runs"]}
    all_systems = set(request["roles"].values()) | extra_systems
    values, systems = _development(
        request["roles"],
        dev,
        qrels,
        clusters,
        snapshot,
        operating_choice=request["operating_choice"],
        additional_runs=extra_systems,
    )
    for key, system in systems.items():
        selected_roles = [role for role, selected in request["roles"].items() if selected == key]
        system["selection_counts_by_role"] = {
            role: request["dev_trial_counts"][role] for role in selected_roles
        }
        system["descriptive_selections"] = [
            entry for entry in request["descriptive_runs"] if entry["system"] == key
        ]
    gain = (
        systems[request["roles"]["teacher"]]["metrics"]["ndcg"]
        - systems[request["roles"]["bm25_A"]]["metrics"]["ndcg"]
    )
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("a positive teacher-minus-BM25 dev gain is required for NI/TOST margins")
    margins = {"total": gain * 0.1, "distill": gain * 0.1 * 0.75, "int8": gain * 0.1 * 0.25}
    families = _families(request["roles"], margins, slices)
    _dev_comparisons(families, values, dev, len(primary_ids))
    test_hashes, test_sources = {}, {}
    for key in sorted(all_systems):
        _, sidecar, hashes = _verified_run(key, "test", population, snapshot)
        if _model_provenance(sidecar) != systems[key]["model_provenance"]:
            raise ValueError(f"test model provenance differs from the dev-selected system: {key}")
        test_hashes[key] = hashes["run_sha256"]
        test_sources[key] = hashes
    known_ids = set(population["query_id"].to_list())
    for family_name, family in families.items():
        keys = {row[side] for row in confirmatory._all_comparisons(family) for side in ("a", "b")}
        keys.update(
            (family.get("retained_gain") or {}).get(role)
            for role in ("student", "teacher", "baseline")
        )
        keys.discard(None)
        keys.update(
            entry["system"]
            for entry in request["descriptive_runs"]
            if entry["family"] == family_name
        )
        family["run_hashes"] = {key: test_hashes[key] for key in sorted(keys)}
        confirmatory._sources(family, known_ids)  # Existing pre-label schema/coverage boundary.
    archive = output.parent / (output.stem + "-inputs")
    recorded = {}
    for label, (path, captured) in {"config": (input_path, raw), **evidence}.items():
        target = archive / f"{label}-{_sha(captured)[:20]}.json"
        if target.resolve() in snapshot.hashes:
            raise ValueError("input archive cannot overwrite an input")
        recorded[label] = {"source": str(path), "sha256": _sha(captured), "archive": str(target)}
    spec = {
        "schema_version": 1,
        "phase": "frozen",
        "gain_table": "linear_corrected",
        "descriptive_gain_tables": list(reporting.TABLES),
        "descriptive_gain_mappings": {table: evaluator.GAINS[table] for table in reporting.TABLES},
        "bootstrap_replicates": 10000,
        "seed": 0,
        "primary_query_ids": primary_ids,
        "query_population_sha256": confirmatory.population_fingerprint(population),
        "primary_population_sha256": confirmatory.population_fingerprint(primary),
        "population_rule": "exclude every test normalized query string observed in train; labels-free selection",
        "analysis_code_hashes": confirmatory.analysis_identity(),
        "auxiliary_input_hashes": auxiliary,
        "catalog_cluster_credit": True,
        "descriptive_clustered_protocol_a": True,
        "descriptive_plain_protocol_b": True,
        "compression_margins": margins,
        "families": families,
        "roles": request["roles"],
        "selection": {
            **{
                key: request[key]
                for key in (
                    "operating_choice",
                    "selected_seeds",
                    "dev_trial_counts",
                    "descriptive_runs",
                )
            },
            "seed_rule": SEED_RULE,
        },
        "secondary_slice_definitions": {
            "S1": "shared text.negation parser flag",
            "S2": "source==parse_pattern",
            "S3": "source==behavioral",
            "S4": "shared negation_checkable flag; fixed matched L5seed1",
        },
        "development": {
            "split": "dev",
            "gain_table": "linear_corrected",
            "systems": systems,
            "teacher_minus_bm25": gain,
            "b_unit": "catalog cluster credit; plain-product bounds descriptive",
            "qrels_source": {
                "path": str(train_dev_path),
                "sha256": snapshot.hashes[train_dev_path.resolve()],
                "role": "dev",
            },
        },
        "test_sources": test_sources,
        "input_provenance": {
            "archives": recorded,
            "source_hashes": {
                str(path): digest for path, digest in sorted(snapshot.hashes.items())
            },
        },
        "frozen_utc": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "review_status": "prepared prospective artifact; final semantic review and commit are still required before any family read",
        "omitted": {"trec": "original optional cut; not part of either fixed family"},
    }
    snapshot.check()
    _unread()
    if output.exists():
        existing = _json(output.read_bytes())
        candidate = {**spec, "frozen_utc": existing.get("frozen_utc")}
        if candidate != existing:
            raise ValueError("refusing to replace a different frozen registration")
        for entry in recorded.values():
            archive_path = Path(entry["archive"])
            if not archive_path.exists() or _sha(archive_path.read_bytes()) != entry["sha256"]:
                raise ValueError("frozen input archive is missing or changed")
        return existing
    output.parent.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    for label, (_, captured) in {"config": (input_path, raw), **evidence}.items():
        target = Path(recorded[label]["archive"])
        if target.exists() and target.read_bytes() != captured:
            raise ValueError("archived input collision or tampering")
        target.write_bytes(captured)
    snapshot.check()
    _unread()
    confirmatory._write(output, spec)
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, dest="input_path")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    prepared = prepare(args.input_path, output=args.out)
    print(
        json.dumps(
            {
                "phase": prepared["phase"],
                "frozen_utc": prepared["frozen_utc"],
                "review_status": prepared["review_status"],
            },
            indent=2,
        )
    )
