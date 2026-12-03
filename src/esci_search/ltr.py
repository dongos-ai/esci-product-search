"""Inference-available features and train-only LambdaMART with corrected ESCI gains.

Agent-written (2026-10-30). Protocol A trains on human judgments. Protocol B reranks a retrieved
pool with that model; unjudged products are never silently converted into training negatives.
Optional cosines are the existing raw-title zero-shot L2 scores, not an interchangeable catalog
encoder. The default serving model uses lexical features only. See docs/study/ltr.md.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import config, leakage, runs, text

KEYS = ["query_id", "product_id"]
FIELDS = ("title", "brand", "color", "bullets")
LABEL_INDEX = {"I": 0, "C": 1, "S": 2, "E": 3}
LABEL_GAIN = [0.0, 0.01, 0.1, 1.0]
COSINE_SYSTEMS = {"cos_bge_small": "L2-bge-small-zs", "cos_minilm_l12": "L2-minilm-l12-zs"}
FEATURE_NAMES = (
    *(f"match_overlap_{f}" for f in (*FIELDS, "all")),
    *(f"match_coverage_{f}" for f in (*FIELDS, "all")),
    "match_jaccard_title",
    "match_phrase_title",
    "len_query_tokens",
    *(f"len_{f}_tokens" for f in FIELDS),
    *(f"missing_{f}" for f in FIELDS),
    "attr_brand_match",
    "attr_color_match",
    "attr_color_conflict",
    "attr_number_match",
    "attr_number_conflict",
    "attr_size_match",
    "attr_size_conflict",
    "query_has_number",
    "query_has_unit",
    "query_has_negation",
    "neg_term_in_title",
    "neg_term_in_all",
)
COLORS = frozenset(
    {
        "black",
        "white",
        "red",
        "blue",
        "green",
        "yellow",
        "orange",
        "pink",
        "purple",
        "brown",
        "gray",
        "grey",
        "silver",
        "gold",
        "navy",
        "beige",
        "teal",
        "ivory",
        "clear",
        "transparent",
    }
)
SIZES = frozenset(
    {
        "xxs",
        "xs",
        "small",
        "medium",
        "large",
        "xl",
        "xxl",
        "xxxl",
        "petite",
        "twin",
        "queen",
        "king",
    }
)
UNITS = frozenset(
    {
        "inch",
        "inches",
        "in",
        "cm",
        "mm",
        "ft",
        "feet",
        "oz",
        "ounce",
        "ounces",
        "lb",
        "lbs",
        "pound",
        "pounds",
        "ml",
        "liter",
        "litre",
        "liters",
        "litres",
        "gallon",
        "gallons",
        "watt",
        "watts",
        "volt",
        "volts",
        "gb",
        "tb",
        "mah",
    }
)
NUMBER = re.compile(r"(?<!\w)\d+(?:\.\d+)?(?!\w)")


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def feature_signature() -> str:
    """Both the feature implementation and shared text parser identify persisted features."""
    return hashlib.sha256((_sha(Path(__file__)) + _sha(Path(text.__file__))).encode()).hexdigest()


def _validate_pairs(pairs: pl.DataFrame) -> None:
    missing = {*KEYS, "query"} - set(pairs.columns)
    if missing:
        raise ValueError(f"pairs missing columns {sorted(missing)}")
    if pairs.select(pl.any_horizontal(pl.col([*KEYS, "query"]).is_null()).any()).item():
        raise ValueError("pairs contain null keys or queries")
    if pairs.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("duplicate candidate pair")
    if (
        pairs.group_by("query_id")
        .agg(pl.col("query").n_unique().alias("n"))
        .filter(pl.col("n") > 1)
        .height
    ):
        raise ValueError("query_id maps to multiple query strings")


@lru_cache(maxsize=3)
def _controlled_terms(words: frozenset[str]) -> frozenset[str]:
    """Attribute vocabularies use precisely the same normalization/stems as query/doc tokens."""
    return frozenset(text.tokenize(" ".join(sorted(words))))


def build_features(
    pairs: pl.DataFrame,
    products: pl.DataFrame,
    *,
    zero_shot_scores: dict[str, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Pointwise catalog/query features, preserving input row order and exact pair coverage.

    Products use cleaned title/brand/color/bullets columns from text.product_frame. Unknown extra
    columns (including labels/source/role) are ignored. Query/product ids are join keys only.
    A missing product or cosine is an error rather than an imputed false negative.
    """
    _validate_pairs(pairs)
    cosines = zero_shot_scores or {}
    if set(cosines) - set(COSINE_SYSTEMS):
        raise ValueError("only registered zero-shot L2 cosines are permitted")
    names = [*FEATURE_NAMES, *sorted(cosines)]
    colors, sizes, units = (_controlled_terms(vocabulary) for vocabulary in (COLORS, SIZES, UNITS))
    leakage.check_feature_columns(names)
    keys = pairs.select(pl.col("query_id").cast(pl.Int64), pl.col("product_id").cast(pl.String))
    if not pairs.height:
        return keys.with_columns([pl.Series(n, [], dtype=pl.Float64) for n in names])
    if "product_id" not in products.columns:
        raise ValueError("products missing product_id")
    wanted = set(keys["product_id"].to_list())
    selected = products.filter(pl.col("product_id").is_in(list(wanted)))
    if selected["product_id"].n_unique() != selected.height:
        raise ValueError("duplicate catalog product_id")
    if selected.height != len(wanted):
        raise ValueError("missing product in catalog")
    product_info = {}
    for row in selected.iter_rows(named=True):
        fields = {f: text.clean_field(row.get(f, "")) for f in FIELDS}
        tokens = {f: text.tokenize(fields[f]) for f in FIELDS}
        sets = {f: set(tokens[f]) for f in FIELDS}
        joined = " ".join(fields.values())
        product_info[row["product_id"]] = (
            fields,
            tokens,
            sets,
            set().union(*sets.values()),
            set(NUMBER.findall(joined)),
            joined,
        )
    query_info = {}
    for query in pairs["query"].unique().to_list():
        clean = text.clean_field(query)
        tokens = text.tokenize(clean)
        query_info[query] = (
            tokens,
            set(tokens),
            set(NUMBER.findall(clean)),
            bool(text.negated_terms(query)),
            clean.casefold(),
        )
    values = np.empty((pairs.height, len(FEATURE_NAMES)), dtype=np.float64)
    for i, (_, pid, query) in enumerate(
        pairs.select("query_id", "product_id", "query").iter_rows()
    ):
        qtokens, qset, qnums, has_neg, qclean = query_info[query]
        fields, tokens, sets, allset, dnums, joined = product_info[pid]
        sets_all = {**sets, "all": allset}
        overlaps = [len(qset & sets_all[f]) for f in (*FIELDS, "all")]
        coverage = [v / len(qset) if qset else 0.0 for v in overlaps]
        qcolors, dcolors = qset & colors, allset & colors
        qsizes, dsizes = qset & sizes, allset & sizes
        union = qset | sets["title"]
        row = [
            *overlaps,
            *coverage,
            len(qset & sets["title"]) / len(union) if union else 0.0,
            float(bool(qclean) and qclean in fields["title"].casefold()),
            len(qtokens),
            *(len(tokens[f]) for f in FIELDS),
            *(not fields[f] for f in FIELDS),
            bool(sets["brand"] and sets["brand"] <= qset),
            bool(qcolors & dcolors),
            bool(qcolors and dcolors and not qcolors & dcolors),
            bool(qnums & dnums),
            bool(qnums and dnums and not qnums & dnums),
            bool(qsizes & dsizes),
            bool(qsizes and dsizes and not qsizes & dsizes),
            bool(qnums),
            bool(qset & units),
            has_neg,
            text.negation_violated(query, fields["title"]) if has_neg else False,
            text.negation_violated(query, joined) if has_neg else False,
        ]
        values[i] = row
    out = keys.hstack(pl.DataFrame(values, schema=list(FEATURE_NAMES), orient="row"))
    for name, frame in sorted(cosines.items()):
        if {*KEYS, "score"} - set(frame.columns):
            raise ValueError(f"{name}: zero-shot frame lacks keys/score")
        if frame.select(pl.struct(KEYS).is_duplicated().any()).item():
            raise ValueError(f"{name}: duplicate zero-shot pair")
        out = out.join(
            frame.select(*KEYS, pl.col("score").cast(pl.Float64).alias(name)),
            on=KEYS,
            how="left",
            maintain_order="left",
        )
        if out[name].null_count() or not out[name].is_finite().all():
            raise ValueError(f"{name}: zero-shot coverage missing or non-finite")
    return out


@dataclass
class Ranker:
    booster: object
    feature_names: list[str]
    metadata: dict = field(default_factory=dict)

    def predict(self, features: pl.DataFrame) -> np.ndarray:
        missing = set(self.feature_names) - set(features.columns)
        if missing:
            raise ValueError(f"ranker feature mismatch; missing {sorted(missing)}")
        if not features.height:
            return np.empty(0, dtype=np.float64)
        matrix = features.select(self.feature_names).to_numpy().astype(np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError("ranker features contain non-finite values")
        return np.asarray(self.booster.predict(matrix, num_threads=2), dtype=np.float64)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        self.booster.save_model(str(temporary))
        temporary.replace(path)
        metadata = {
            **self.metadata,
            "feature_names": self.feature_names,
            "model_sha256": _sha(path),
            "feature_signature": feature_signature(),
            "provenance": "agent-written (2026-10-30)",
        }
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return path


def model_path(*, seed: int = 1, with_negation: bool = True, include_cosines: bool = False) -> Path:
    variant = "cosine" if include_cosines else "lexical"
    if not with_negation:
        variant += "-noneg"
    return config.models_dir() / "L5" / f"{variant}-s{seed}.txt"


def load_model(path: Path | None = None, *, seed: int = 1, with_negation: bool = True) -> Ranker:
    import lightgbm as lgb

    path = Path(path) if path is not None else model_path(seed=seed, with_negation=with_negation)
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata.get("model_sha256") != _sha(path):
        raise ValueError("model hash mismatch")
    if metadata.get("feature_signature") != feature_signature():
        raise ValueError("model feature implementation changed: retrain instead of mixing versions")
    names = leakage.check_feature_columns(metadata["feature_names"])
    booster = lgb.Booster(model_file=str(path))
    if booster.feature_name() != names:
        raise ValueError("model feature schema differs from manifest")
    return Ranker(booster, names, metadata)


def fit_ranker(
    features: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    seed: int,
    iterations: int = 160,
    with_negation: bool = True,
    split: str = "train",
) -> Ranker:
    """Fixed-budget LambdaMART fit; dev labels are never accepted for fitting/early stopping.

    No labels or learned training scores are features. Downstream train predictions would need
    out-of-fold models, so this module intentionally does not write in-sample train run files.
    """
    import lightgbm as lgb

    if split != "train":
        raise ValueError("fit_ranker accepts train only")
    if not features.height:
        raise ValueError("cannot fit empty training features")
    if iterations < 1 or not isinstance(seed, int):
        raise ValueError("iterations must be positive and seed an integer")
    if features.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("duplicate training pair")
    if {*KEYS, "esci_label"} - set(labels.columns):
        raise ValueError("training labels missing columns")
    if labels.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("duplicate label pair")
    if (
        labels.height != features.height
        or labels.join(features.select(KEYS), on=KEYS, how="anti").height
    ):
        raise ValueError("training label coverage must match features exactly")
    if labels["esci_label"].null_count() or not labels["esci_label"].is_in(list(LABEL_INDEX)).all():
        raise ValueError("unknown or null training label")
    names = leakage.check_feature_columns([c for c in features.columns if c not in KEYS])
    if not with_negation:
        names = [n for n in names if not n.startswith("neg_term_") and n != "query_has_negation"]
    if not names:
        raise ValueError("no model features")
    frame = features.join(labels.select(*KEYS, "esci_label"), on=KEYS, how="left").sort(KEYS)
    x = frame.select(names).to_numpy().astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("training features contain non-finite values")
    y = np.asarray([LABEL_INDEX[v] for v in frame["esci_label"].to_list()], dtype=np.int32)
    groups = frame.group_by("query_id", maintain_order=True).len()["len"].to_numpy()
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "label_gain": LABEL_GAIN,
        "lambdarank_truncation_level": 50,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "max_depth": -1,
        "lambda_l2": 1.0,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "data_random_seed": seed,
        "num_threads": 2,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    dataset = lgb.Dataset(x, label=y, group=groups, feature_name=names, free_raw_data=True)
    booster = lgb.train(params, dataset, num_boost_round=iterations)
    return Ranker(
        booster,
        names,
        {
            "seed": seed,
            "iterations": iterations,
            "training_split": "train",
            "training_queries": len(groups),
            "training_rows": frame.height,
            "label_gain": LABEL_GAIN,
            "truncation_level": 50,
            "num_threads": 2,
            "with_negation": with_negation,
        },
    )


def _verified_cosines(split: str) -> dict[str, pl.DataFrame]:
    frames = {}
    for feature, system in COSINE_SYSTEMS.items():
        path = runs.run_path("A", split, system)
        side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if side.get("sha256") != _sha(path):
            raise ValueError(f"{system}: zero-shot run hash mismatch")
        frames[feature] = runs.read_run("A", split, system)
    return frames


def feature_frame(
    split: str, *, include_cosines: bool = False, force: bool = False
) -> pl.DataFrame:
    """Cache only unlabelled features. Source files, code and optional run bytes identify it."""
    if split not in runs.SPLITS:
        raise ValueError("unknown split")
    candidate_path = config.prepared_dir() / (
        "us_test_candidates.parquet" if split == "test" else "us_train_dev.parquet"
    )
    key = {
        "split": split,
        "feature_signature": feature_signature(),
        "candidate_sha256": _sha(candidate_path),
        "catalog_sha256": _sha(text.products_clean_path()),
        "include_cosines": include_cosines,
    }
    if include_cosines:
        key["cosine_sha256"] = {
            n: _sha(runs.run_path("A", split, s)) for n, s in COSINE_SYSTEMS.items()
        }
    path = (
        config.artifacts_dir()
        / "ltr"
        / "features"
        / f"{split}-{'cosine' if include_cosines else 'lexical'}.parquet"
    )
    side = path.with_suffix(".json")
    if not force and path.exists() and side.exists():
        old = json.loads(side.read_text(encoding="utf-8"))
        if old.get("key") == key and old.get("sha256") == _sha(path):
            return pl.read_parquet(path)
    candidates = runs.candidates(split).select(*KEYS, "query")
    products = text.product_frame(columns=list(FIELDS))
    frame = build_features(
        candidates, products, zero_shot_scores=_verified_cosines(split) if include_cosines else None
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    frame.write_parquet(temporary, compression="zstd")
    temporary.replace(path)
    side.write_text(json.dumps({"key": key, "sha256": _sha(path)}, indent=2), encoding="utf-8")
    return frame


def system_name(seed: int, *, with_negation: bool = True, include_cosines: bool = False) -> str:
    return f"L5-lambdamart{'-cosine' if include_cosines else ''}{'-noneg' if not with_negation else ''}-s{seed}"


def train(
    *,
    seeds=(1, 2, 3),
    iterations: int = 160,
    with_negation: bool = True,
    include_cosines: bool = False,
    force: bool = False,
) -> list[dict]:
    features = feature_frame("train", include_cosines=include_cosines)
    labels = runs.labels("train")
    train_hash = _sha(config.prepared_dir() / "us_train_dev.parquet")
    feature_hash = hashlib.sha256(features.write_json().encode()).hexdigest()
    outputs = []
    for seed in seeds:
        path = model_path(seed=seed, with_negation=with_negation, include_cosines=include_cosines)
        identity = {
            "training_data_sha256": train_hash,
            "training_features_sha256": feature_hash,
            "seed": seed,
            "iterations": iterations,
            "with_negation": with_negation,
            "include_cosines": include_cosines,
        }
        reuse = False
        if path.exists() and not force:
            old = load_model(path)
            reuse = all(old.metadata.get(k) == v for k, v in identity.items())
        started = time.perf_counter()
        if not reuse:
            model = fit_ranker(
                features, labels, seed=seed, iterations=iterations, with_negation=with_negation
            )
            model.metadata.update(identity)
            model.save(path)
        outputs.append(
            {
                "path": str(path),
                "reused": reuse,
                "seconds": time.perf_counter() - started,
                "seed": seed,
            }
        )
    return outputs


def score(
    *,
    split: str = "dev",
    seeds=(1, 2, 3),
    with_negation: bool = True,
    include_cosines: bool = False,
    protocol: str = "A",
    input_system: str | None = None,
) -> list[dict]:
    """Write A coverage-complete runs or rerank a B pool without reading test labels."""
    if split == "train":
        raise ValueError(
            "train run scores require cross-fitting; in-sample scores are not exported"
        )
    if split not in ("dev", "test") or protocol not in runs.PROTOCOLS:
        raise ValueError("unknown split/protocol")
    if protocol == "B":
        if include_cosines:
            raise ValueError(
                "Protocol B needs catalog-matched cosines; A raw-title L2 runs cannot fill its pool"
            )
        if not input_system:
            raise ValueError("Protocol B requires an input_system retrieval pool")
        pool = runs.read_run("B", split, input_system)
        queries = runs.candidates(split).select("query_id", "query").unique()
        pairs = pool.select(KEYS).join(queries, on="query_id", how="left")
        features = build_features(pairs, text.product_frame(columns=list(FIELDS)))
    else:
        features = feature_frame(split, include_cosines=include_cosines)
    outputs = []
    for seed in seeds:
        path = model_path(seed=seed, with_negation=with_negation, include_cosines=include_cosines)
        model = load_model(path)
        name = system_name(seed, with_negation=with_negation, include_cosines=include_cosines)
        frame = features.select(KEYS).with_columns(pl.Series("score", model.predict(features)))
        if protocol == "B":
            frame = frame.sort(
                ["query_id", "score", "product_id"], descending=[False, True, False]
            ).with_columns(
                pl.col("product_id").cum_count().over("query_id").cast(pl.Int32).alias("rank")
            )
            name = f"B-{name}"
        output = runs.write_run(
            frame,
            protocol=protocol,
            split=split,
            system=name,
            meta={
                "rung": "L5",
                "seed": seed,
                "model_sha256": _sha(path),
                "model_path": str(path),
                "feature_signature": feature_signature(),
                "description": "train-only LambdaMART; corrected ESCI gains; lexical pointwise features",
                "config": {
                    "include_cosines": include_cosines,
                    "with_negation": with_negation,
                    "input_system": input_system,
                    "unjudged_training_policy": "not used",
                },
                "dev_configs": 1,
            },
        )
        outputs.append(
            {
                "system": name,
                "path": str(output),
                "rows": frame.height,
                "queries": frame["query_id"].n_unique(),
            }
        )
    return outputs
