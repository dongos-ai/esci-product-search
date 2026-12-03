"""Ladder, power and anchor-read reporting: from run files to the tables the README and prereg print.

What it does: names and groups systems (`{rung}-{name}[-s{seed}][-{variant}]`), picks the
median-dev seed and the reference rungs, turns evaluator per-query frames into one-sample and
paired cluster-bootstrap summaries, builds the power rows (proxy SD_d, Holm-adjusted MDDs, the
smallest resolvable NI and TOST margins), and holds the anchor gate and the markdown helpers.

Agent-written (2026-10-28). Every metric comes from evaluator.py and every interval, SD_d, MDD
and margin from stats.py; this module only aligns per-query arrays, calls them and formats what
they return. The commands that use it are `esci ladder`, `esci power` and `esci anchor-read`
(src/esci_search/commands/). Study guide: docs/study/reporting-and-prereg.md.

Conventions:
- Dev only, except anchor_gate() and aggregate_tables(), which see test aggregates inside
  `esci anchor-read` and never a per-query test number.
- Per-query arrays are aligned on the split's query_id order (evaluate_frame's order). A metric
  that is undefined for a query (Exact-P@4 without a judged Exact) is NaN here and is dropped
  from that metric's mean and bootstrap; the count dropped is always reported.
- Differences are system minus reference. Irrelevant@4 and the negation violation rate are
  lower-is-better, so a negative difference is an improvement there.
- Clusters are the normalized query (query_norm), as in stats.py.
- Nothing is rounded before a comparison; rounding happens only in markdown.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from esci_search import config

B_DEFAULT = 10_000
SEED_DEFAULT = 0
TABLES = ("linear_corrected", "linear_swapped", "exp_corrected", "exp_swapped")
PRIMARY_TABLE = "linear_corrected"
CUTOFFS = (4, 10)
HEADLINE = ("ndcg", "ndcg@10", "irrelevant@4", "exact_p@4")
POWER_METRICS = ("ndcg", "irrelevant@4", "exact_p@4")
LOWER_IS_BETTER = frozenset({"irrelevant@4", "violation@1"})
LABELS = {
    "ndcg": "nDCG (full list)",
    "ndcg@10": "nDCG@10",
    "irrelevant@4": "Irrelevant@4",
    "exact_p@4": "Exact-P@4",
    "violation@1": "Negation violation@1",
}
N_TEST = 8956
ALPHA = 0.05
POWER = 0.8
FAMILY_M = {"family1": 8, "family2": 3, "slices": 4}

L0_SYSTEM = "L0-random"
L1_REFERENCE = "L1-bm25-tuned"
L4_COMPARATOR = "L4-readme-s*"  # carve variant without the 400-query holdout (prereg)
L4_ROBUSTNESS = "L4-readme-h400-s*"  # carve variant with the holdout: disclosed robustness rows
SLICE_FLAGS = ("negation", "number_unit", "long", "hard")
REPORT_VERSION = "1"

MEDIAN_SEED_RULE = (
    "the seed whose dev full-list nDCG (linear_corrected, tie-aware, all dev queries, unrounded) "
    "is the median of its group; an exact tie goes to the lower seed number; with an even "
    "number of seeds, the lower of the two middle values"
)

_SEED = re.compile(r"^(?P<base>.+?)-s(?P<seed>\d+)(?P<variant>(?:-[A-Za-z0-9]+)*)$")


# ------------------------------------------------------------------------------------- naming


@dataclass(frozen=True)
class SystemName:
    """A system name split by the convention `{rung}-{name}[-s{seed}][-{variant}]`."""

    name: str
    rung: str
    base: str
    seed: int | None
    variant: str

    @property
    def group(self) -> str | None:
        """The seed group, e.g. "L4-readme-s*" or "L7-distilled-s*-int8"; None without a seed."""
        return None if self.seed is None else f"{self.base}-s*{self.variant}"


def parse_system(name: str, rung: str | None = None) -> SystemName:
    """Split a system name. The rung is the sidecar's when given, else the name's first token."""
    match = _SEED.match(name)
    rung = rung or name.split("-", 1)[0]
    if match:
        return SystemName(name, rung, match["base"], int(match["seed"]), match["variant"])
    return SystemName(name, rung, name, None, "")


def seed_groups(names: Iterable[str]) -> dict[str, dict[int, str]]:
    """Multi-seed groups: {group: {seed: system}} for every group with at least two seeds."""
    groups: dict[str, dict[int, str]] = {}
    for name in names:
        parsed = parse_system(name)
        if parsed.group is not None:
            groups.setdefault(parsed.group, {})[parsed.seed] = name
    return {g: dict(sorted(s.items())) for g, s in sorted(groups.items()) if len(s) >= 2}


def median_seed(values: Mapping[int, float]) -> int:
    """The median-dev seed (MEDIAN_SEED_RULE): sort by (value, seed), take index (k - 1) // 2."""
    if not values:
        raise ValueError("no seeds")
    for seed, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"seed {seed} has a non-finite dev value {value}")
    order = sorted(values.items(), key=lambda kv: (kv[1], kv[0]))
    return order[(len(order) - 1) // 2][0]


def entities(values: Mapping[str, float]) -> dict[str, dict]:
    """Single systems and seed groups as comparable units: {key: {"members", "value", "rep"}}.

    A seed group counts once, by the mean of its seeds' values, and is represented by its
    median-dev seed; a system outside any multi-seed group is its own entity.
    """
    groups = seed_groups(values)
    grouped = {name for seeds in groups.values() for name in seeds.values()}
    out: dict[str, dict] = {}
    for group, seeds in groups.items():
        by_seed = {seed: values[name] for seed, name in seeds.items()}
        out[group] = {
            "members": list(seeds.values()),
            "value": float(np.mean(list(by_seed.values()))),
            "rep": seeds[median_seed(by_seed)],
        }
    for name, value in values.items():
        if name not in grouped:
            out[name] = {"members": [name], "value": float(value), "rep": name}
    return out


def representatives(
    values: Mapping[str, float], rungs: Mapping[str, str], comparator: str = L4_COMPARATOR
) -> dict[str, str]:
    """rung -> the system that stands for it: the best entity by dev value, except rung L4,
    which is the pre-registered comparator group's median-dev seed when that group exists."""
    ents = entities(values)
    best: dict[str, tuple[float, str, str]] = {}
    for key, ent in ents.items():
        rung = rungs[ent["rep"]]
        cand = (ent["value"], key, ent["rep"])
        if rung not in best or (cand[0], cand[1]) > (best[rung][0], best[rung][1]):
            best[rung] = cand
    out = {rung: rep for rung, (_, _, rep) in best.items()}
    if comparator in ents:
        out[rungs[ents[comparator]["rep"]]] = ents[comparator]["rep"]
    return dict(sorted(out.items()))


def references(
    values: Mapping[str, float], rungs: Mapping[str, str], comparator: str = L4_COMPARATOR
) -> dict[str, str | None]:
    """The rungs every system is compared with, when present: closed-form random, tuned BM25,
    the best L3 on dev, and the L4 comparator's median-dev seed."""
    ents = entities(values)
    l3 = [(e["value"], k, e["rep"]) for k, e in ents.items() if rungs[e["rep"]] == "L3"]
    return {
        "L0": L0_SYSTEM if L0_SYSTEM in values else None,
        "L1": L1_REFERENCE if L1_REFERENCE in values else None,
        "best_L3": max(l3)[2] if l3 else None,
        "L4": ents[comparator]["rep"] if comparator in ents else None,
    }


def recipe_issues(sidecars: Mapping[int, Mapping]) -> list[str]:
    """Why the seeds of a group may not share one recipe ({seed: sidecar}): their descriptions
    (seed mentions removed) or their config.data blocks differ. Seeds of one recipe differ only
    in the seed, so a group that mixes recipes has no meaningful seed SD or median-dev seed."""

    def norm(text) -> str:
        return re.sub(r"\bseeds?\s*\d+\b|-s\d+\b", "", str(text or "")).strip()

    issues = []
    descriptions = {s: norm(sc.get("description")) for s, sc in sidecars.items()}
    if len(set(descriptions.values())) > 1:
        by_text: dict[str, list[str]] = {}
        for s, text in sorted(descriptions.items()):
            by_text.setdefault(text, []).append(f"s{s}")
        issues.append(
            "descriptions differ: "
            + " / ".join(f"{','.join(v)}: ...{k[-90:]!r}" for k, v in by_text.items())
        )
    blocks = {}
    for s, sc in sidecars.items():
        cfg = sc.get("config")
        if isinstance(cfg, Mapping) and "data" in cfg:
            blocks[s] = json.dumps(cfg["data"], sort_keys=True, default=str)
    if blocks and (len(blocks) < len(sidecars) or len(set(blocks.values())) > 1):
        issues.append("config.data differs between seeds")
    return issues


def dev_configs(name: str, rung: str, sidecar: Mapping) -> dict:
    """How many dev configurations were tried for a system, and where that number comes from.

    Read from the sidecar when it says so: `n_dev_configs` (top level or under config), or a
    `grid` / `dev_grid` of value lists (the product of their lengths). Otherwise the protocol
    fixes it at 1 for systems that select nothing on dev: closed-form random, zero-shot rungs,
    and the published L4 recipe (its seeds are replicates, not configurations). Anything else
    is "not recorded".
    """
    config_block = sidecar.get("config") if isinstance(sidecar.get("config"), Mapping) else {}
    for where in (sidecar, config_block):
        for key in ("n_dev_configs", "dev_configs_tried", "n_configs"):
            value = where.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
                return {"n": value, "source": f"sidecar {key}"}
        for key in ("grid", "dev_grid"):
            grid = where.get(key)
            if isinstance(grid, Mapping) and grid and all(
                isinstance(v, (list, tuple)) for v in grid.values()
            ):
                return {"n": math.prod(len(v) for v in grid.values()), "source": f"sidecar {key}"}
            if isinstance(grid, (list, tuple)) and grid:
                return {"n": len(grid), "source": f"sidecar {key}"}
    description = str(sidecar.get("description", "")).lower()
    if name == L0_SYSTEM:
        return {"n": 1, "source": "closed form: selects nothing"}
    if rung in ("L2", "L3") and (name.endswith("-zs") or "zero-shot" in description):
        return {"n": 1, "source": "zero-shot: nothing tuned on dev"}
    if rung.startswith("L4") and isinstance(config_block.get("recipe"), Mapping):
        return {"n": 1, "source": "published recipe: nothing tuned on dev; seeds are replicates"}
    return {"n": None, "source": "not recorded (sidecar has no n_dev_configs)"}


# --------------------------------------------------------------------------------- statistics


def metric_array(frame, metric: str) -> np.ndarray:
    """One per-query metric column as float64, nulls as NaN."""
    import polars as pl

    return frame[metric].cast(pl.Float64).to_numpy().astype(float, copy=True)


def summarize(
    values: Sequence[float] | np.ndarray,
    clusters: Sequence | np.ndarray,
    *,
    B: int = B_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> dict:
    """Mean over the queries where the metric is defined, with its 95% one-sample percentile CI
    from stats.cluster_bootstrap_mean (descriptive, no p-value), n and the count dropped."""
    from esci_search import stats

    x = np.asarray(values, dtype=float)
    cl = np.asarray(clusters)
    if x.shape != cl.shape:
        raise ValueError(f"values and clusters are not aligned: {x.shape} vs {cl.shape}")
    keep = np.isfinite(x)
    out = {"n": int(keep.sum()), "n_excluded": int((~keep).sum())}
    if not keep.any():
        return {**out, "mean": None, "ci_low": None, "ci_high": None, "se": None, "n_clusters": 0}
    k = int(np.unique(cl[keep]).size)
    if k < 2:  # no between-cluster variance to resample: report the mean without a CI
        return {**out, "mean": float(x[keep].mean()), "ci_low": None, "ci_high": None,
                "se": None, "n_clusters": k}
    res = stats.cluster_bootstrap_mean(x[keep], cl[keep], B=B, seed=seed)
    return {
        **out,
        "mean": res.mean,
        "ci_low": res.ci_low,
        "ci_high": res.ci_high,
        "se": res.se,
        "n_clusters": res.n_clusters,
    }


def paired(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    clusters: Sequence | np.ndarray,
    *,
    B: int = B_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> dict:
    """mean(a) - mean(b) over the queries where both are defined, from
    stats.cluster_paired_bootstrap: the 95% CI (two-test hull), the two-sided p-value for no
    difference, the cluster-aware SD_d and the bootstrap SE."""
    from esci_search import stats

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    cl = np.asarray(clusters)
    if not (a.shape == b.shape == cl.shape):
        raise ValueError(f"a, b and clusters are not aligned: {a.shape}, {b.shape}, {cl.shape}")
    keep = np.isfinite(a) & np.isfinite(b)
    out = {"n": int(keep.sum()), "n_excluded": int((~keep).sum())}
    if keep.sum() < 2 or np.unique(cl[keep]).size < 2:
        diff = float((a[keep] - b[keep]).mean()) if keep.any() else None
        return {**out, "diff": diff, "ci_low": None, "ci_high": None, "p_value": None}
    res = stats.cluster_paired_bootstrap(a[keep], b[keep], cl[keep], B=B, seed=seed)
    return {
        **out,
        "diff": res.diff,
        "ci_low": res.ci_low,
        "ci_high": res.ci_high,
        "p_value": res.p_value,
        "se": res.se,
        "sd_d": res.sd_d,
        "skewness": res.skewness,
        "mean_a": res.mean_a,
        "mean_b": res.mean_b,
        "n_clusters": res.n_clusters,
    }


def seed_block(values: Mapping[int, float]) -> dict:
    """stats.seed_summary over one value per seed, plus the values themselves. For a raw metric
    only mean/sd/se matter; for an effect (seed minus a reference) `claim` is the plan's rule."""
    from esci_search import stats

    ordered = dict(sorted(values.items()))
    out = {"values": {str(k): v for k, v in ordered.items()}, "k": len(ordered)}
    if len(ordered) < 2:
        return out
    s = stats.seed_summary(list(ordered.values()))
    return {
        **out,
        "mean": s.mean,
        "sd": s.sd,
        "se": s.se,
        "min": min(ordered.values()),
        "max": max(ordered.values()),
        "sign_consistent": s.sign_consistent,
        "claim": s.claim,
    }


def multipliers(ms: Iterable[int] = (1, 3, 4, 8), alpha: float = ALPHA, power: float = POWER):
    """{"m1": 2.80, "m3": 3.24, ...}: stats.mdd_multiplier per family size."""
    from esci_search import stats

    return {f"m{m}": stats.mdd_multiplier(m, alpha, power) for m in ms}


def power_row(
    d: Sequence[float] | np.ndarray,
    clusters: Sequence | np.ndarray,
    n_test: int,
    *,
    ms: Iterable[int] = (1, 3, 8),
    alpha: float = ALPHA,
    power: float = POWER,
) -> dict:
    """Proxy SD_d of per-query paired differences d (cluster-aware, stats.effective_sd), and
    what it implies at n_test: the MDD at each family size m (Holm's strictest step, so
    conservative), and the smallest NI and TOST margins a level-alpha/m test passes with the
    given power when the true difference is 0. NaN entries of d are dropped and counted."""
    from esci_search import stats

    d = np.asarray(d, dtype=float)
    cl = np.asarray(clusters)
    keep = np.isfinite(d)
    d, cl = d[keep], cl[keep]
    if d.size < 2:
        raise ValueError("need at least 2 defined differences for an SD")
    sd_d = stats.effective_sd(d, cl)
    ms = tuple(ms)
    return {
        "n_dev": int(d.size),
        "n_dev_excluded": int((~keep).sum()),
        "n_dev_clusters": int(np.unique(cl).size),
        "mean_diff": float(d.mean()),
        "sd_d": sd_d,
        "sd_plain": float(d.std(ddof=1)),
        "n_test": int(n_test),
        "mdd": {f"m{m}": stats.mdd(sd_d, n_test, m=m, alpha=alpha, power=power) for m in ms},
        "ni_margin_min": {
            f"m{m}": stats.smallest_ni_margin(sd_d, n_test, m=m, alpha=alpha, power=power)
            for m in ms
        },
        "tost_margin_min": {
            f"m{m}": stats.smallest_tost_margin(sd_d, n_test, m=m, alpha=alpha, power=power)
            for m in ms
        },
    }


def max_sd_for_margin(
    margin: float, n: int, m: int, kind: str = "ni", alpha: float = ALPHA, power: float = POWER
) -> float:
    """The largest SD_d at which `margin` is still resolvable (the inverse of
    stats.smallest_ni_margin / smallest_tost_margin, which are linear in SD_d)."""
    from esci_search import stats

    fn = stats.smallest_ni_margin if kind == "ni" else stats.smallest_tost_margin
    unit = fn(1.0, n, m=m, alpha=alpha, power=power)
    return margin / unit


# ----------------------------------------------------------------------------------- anchors


def anchor_gate(values: Mapping[str, float], expect: float, tol: float) -> dict:
    """The anchor-read gate: every system's value within +-tol of expect, compared unrounded.

    With several seeds this is "the seed range lies inside expect +- tol": one seed outside
    fails the gate, however close the mean is. Never round a near-miss into a pass.
    """
    if not values:
        raise ValueError("no values to gate")
    if not (tol >= 0 and math.isfinite(tol) and math.isfinite(expect)):
        raise ValueError(f"expect and tol must be finite and tol >= 0, got {expect}, {tol}")
    diffs = {name: abs(v - expect) for name, v in values.items()}
    within = {name: d <= tol for name, d in diffs.items()}
    lo, hi = min(values.values()), max(values.values())
    passed = all(within.values())
    outside = [name for name, ok in within.items() if not ok]
    reason = (
        f"all {len(values)} within +-{tol} of {expect} (range {lo:.6f} to {hi:.6f})"
        if passed
        else f"{', '.join(outside)} outside +-{tol} of {expect} (range {lo:.6f} to {hi:.6f})"
    )
    return {
        "expect": expect,
        "tol": tol,
        "values": dict(values),
        "abs_diff": diffs,
        "within": within,
        "range": [lo, hi],
        "spread": hi - lo,
        "pass": passed,
        "verdict": "PASS" if passed else "FAIL",
        "reason": reason,
    }


def aggregate_tables(frames: Mapping[str, object]) -> dict:
    """Means over queries of full-list nDCG and nDCG@10 per gain table, plus n and the count of
    zero-IDCG queries, from evaluate_frame outputs. Nothing per query survives."""
    from esci_search import evaluator

    out: dict = {"ndcg": {}, "ndcg@10": {}}
    for table, frame in frames.items():
        agg = evaluator.aggregate(frame)
        out["ndcg"][table] = agg["ndcg"]
        out["ndcg@10"][table] = agg["ndcg@10"]
        out["n_queries"] = agg["n"]
        out.setdefault("n_zero_idcg", {})[table] = agg.get("n_zero_idcg")
    if {"linear_corrected", "linear_swapped"} <= set(out["ndcg"]):
        out["gap_linear"] = out["ndcg"]["linear_corrected"] - out["ndcg"]["linear_swapped"]
        out["gap_linear@10"] = (
            out["ndcg@10"]["linear_corrected"] - out["ndcg@10"]["linear_swapped"]
        )
    if {"exp_corrected", "exp_swapped"} <= set(out["ndcg"]):
        out["gap_exp"] = out["ndcg"]["exp_corrected"] - out["ndcg"]["exp_swapped"]
    return out


# ----------------------------------------------------------------------------- data plumbing


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def read_run_bytes(path: Path):
    """(frame, sha256) from one read of the file, so the hash describes exactly what was
    evaluated even if another process replaces the file meanwhile."""
    import polars as pl

    data = Path(path).read_bytes()
    return pl.read_parquet(io.BytesIO(data)), hashlib.sha256(data).hexdigest()


def code_sha256() -> str:
    """Hash of the code every cached result depends on: evaluator, stats, text and this module."""
    here = Path(__file__).resolve().parent
    h = hashlib.sha256(REPORT_VERSION.encode())
    for name in ("evaluator.py", "stats.py", "text.py", "reporting.py"):
        h.update(name.encode() + b"\x00" + (here / name).read_bytes())
    return h.hexdigest()


def evaluate_tables(run, qrels, tables: Sequence[str] = TABLES) -> dict:
    """evaluator.evaluate_frame under each gain table, cutoffs 4 and 10."""
    from esci_search import evaluator

    return {
        t: evaluator.evaluate_frame(run, qrels, gains=evaluator.GAINS[t], cutoffs=CUTOFFS)
        for t in tables
    }


@dataclass
class SplitContext:
    """A labeled split's qrels, its query order, clusters and slice flags, aligned."""

    split: str
    qrels: object
    query_ids: np.ndarray
    clusters: np.ndarray
    slices: object | None
    labels_sha: str
    slices_sha: str
    n_judgments: int


def load_context(split: str = "dev", with_slices: bool = True) -> SplitContext:
    """Labels, query_norm clusters and text.slice_table flags for train or dev, in query_id order.

    Test is refused: its labels are sealed, and its per-query metrics exist only inside a
    ledgered read.
    """
    import polars as pl

    from esci_search import runs, text

    if split == "test":
        raise PermissionError("test labels are sealed: dev only (anchor-read for anchors)")
    qrels = runs.labels(split)
    queries = (
        runs.candidates(split)
        .select("query_id", "query_norm")
        .unique("query_id")
        .sort("query_id")
    )
    judged = qrels.select("query_id").unique().sort("query_id")
    if queries["query_id"].to_list() != judged["query_id"].to_list():
        raise ValueError(f"{split}: candidate and label query sets differ")
    slices = None
    slices_sha = ""
    if with_slices:
        slices = (
            queries.select("query_id")
            .join(text.slice_table(split).drop("query_norm"), on="query_id", how="left")
            .with_columns(pl.col("source").fill_null("unknown"))
        )
        flags = slices.select(
            "query_id",
            "source",
            *SLICE_FLAGS,
            "negation_checkable",
            pl.col("checkable_terms").list.join("\x1f").alias("checkable_terms"),
        )
        slices_sha = hashlib.sha256(flags.write_csv().encode()).hexdigest()
    labels_sha = file_sha256(config.prepared_dir() / "us_train_dev.parquet")
    return SplitContext(
        split=split,
        qrels=qrels,
        query_ids=queries["query_id"].to_numpy(),
        clusters=queries["query_norm"].to_numpy().astype(str),
        slices=slices,
        labels_sha=labels_sha,
        slices_sha=slices_sha,
        n_judgments=qrels.height,
    )


def slice_masks(slices) -> dict[str, np.ndarray]:
    """Boolean masks over the context's query order: the hard-segment flags, their complement
    (not_hard) and one mask per ESCI source tag."""
    masks = {s: slices[s].to_numpy().astype(bool) for s in SLICE_FLAGS}
    masks["not_hard"] = ~masks["hard"]
    for src in sorted(set(slices["source"].to_list())):
        masks[f"source:{src}"] = (slices["source"] == src).to_numpy().astype(bool)
    return masks


@dataclass
class SystemRecord:
    """One evaluated system: where its numbers came from and its per-query frames by table."""

    name: str
    rung: str
    sha256: str
    sidecar: dict
    run: object = None
    frames: dict = field(default_factory=dict)
    synthetic: bool = False
    warnings: list = field(default_factory=list)


def _sidecars(protocol: str, split: str) -> tuple[list[dict], list[str]]:
    """Sidecars of one protocol and split, via runs.list_runs(); if a sidecar is mid-write and
    unreadable, fall back to a tolerant scan that skips it with a warning."""
    from esci_search import runs

    warnings: list[str] = []
    for attempt in range(3):
        try:
            entries = runs.list_runs()
            break
        except (OSError, ValueError) as err:
            warnings.append(f"runs.list_runs() failed ({err}); retry {attempt + 1}")
            time.sleep(1.0)
    else:
        entries = []
        for path in sorted((config.runs_dir() / protocol / split).glob("*.json")):
            try:
                entries.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as err:
                warnings.append(f"skipped unreadable sidecar {path.name}: {err}")
    keep = [e for e in entries if e.get("protocol") == protocol and e.get("split") == split]
    return sorted(keep, key=lambda e: e["system"]), warnings


def load_systems(
    ctx: SplitContext, names: Sequence[str] | None = None, include_random: bool = True
) -> tuple[dict[str, SystemRecord], list[str]]:
    """Read and evaluate every Protocol A run file of the context's split (or only `names`),
    plus the closed-form random rung L0 as an in-memory all-tied run (no run file: the
    tie-aware evaluator returns the closed-form expectation, which commands/anchor.py checks to
    1e-12). Each file's sha256 is taken from the bytes evaluated and checked against its
    sidecar."""
    import polars as pl

    from esci_search import runs

    entries, warnings = _sidecars("A", ctx.split)
    wanted = set(names) if names else None
    found = {e["system"] for e in entries}
    if wanted:
        for missing in sorted(wanted - found - {L0_SYSTEM}):
            warnings.append(f"{missing}: no Protocol A {ctx.split} sidecar; skipped")
    systems: dict[str, SystemRecord] = {}
    if include_random and (wanted is None or L0_SYSTEM in wanted):
        run0 = ctx.qrels.select("query_id", "product_id", pl.lit(0.0).alias("score"))
        systems[L0_SYSTEM] = SystemRecord(
            name=L0_SYSTEM,
            rung="L0",
            sha256=f"closed-form:{ctx.labels_sha[:16]}",
            sidecar={"description": "closed-form random: in-memory all-tied run"},
            run=run0,
            frames=evaluate_tables(run0, ctx.qrels),
            synthetic=True,
        )
    for entry in entries:
        name = entry["system"]
        if wanted is not None and name not in wanted:
            continue
        path = runs.run_path("A", ctx.split, name)
        if not path.exists():
            warnings.append(f"{name}: sidecar without a run file; skipped")
            continue
        frame, sha = read_run_bytes(path)
        record = SystemRecord(
            name=name,
            rung=str(entry.get("rung") or parse_system(name).rung),
            sha256=sha,
            sidecar=entry,
            run=frame.select("query_id", "product_id", "score"),
        )
        if entry.get("sha256") != sha:
            record.warnings.append(
                f"{name}: run file sha256 {sha[:12]} differs from its sidecar's "
                f"{str(entry.get('sha256'))[:12]} (rewritten after its sidecar, or mid-rewrite)"
            )
        try:
            record.frames = evaluate_tables(frame, ctx.qrels)
        except ValueError as err:
            warnings.append(f"{name}: not evaluated ({err})")
            continue
        ids = record.frames[PRIMARY_TABLE]["query_id"].to_numpy()
        if not np.array_equal(ids, ctx.query_ids):
            warnings.append(f"{name}: query order differs from the labels; skipped")
            continue
        systems[name] = record
        warnings.extend(record.warnings)
    return systems, warnings


class ResultCache:
    """A JSON file of finished results keyed by content (run sha256s, labels, code, B, seed), so
    a long command stopped by --max-minutes resumes where it stopped and never reuses a result
    whose inputs changed. Dev only: it holds no test number."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict = {}
        self.new = 0
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.data = {}

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        self.new += 1
        if self.new % 50 == 0:
            self.flush()

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".part")
        tmp.write_text(json.dumps(jsonable(self.data)), encoding="utf-8")
        tmp.replace(self.path)


def cache_key(*parts) -> str:
    return "|".join(str(p) for p in parts)


# ---------------------------------------------------------------------------------- output


def jsonable(obj):
    """Plain JSON types: numpy scalars to Python, non-finite floats to "inf" / "-inf" / "nan"
    strings (strict JSON has no Infinity), tuples to lists, keys to strings."""
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isnan(f):
            return "nan"
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        return f
    return obj


def write_json(path: Path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(
        json.dumps(jsonable(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)
    return path


def write_text(path: Path, content: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)
    return path


def _num(x) -> float | None:
    if x is None:
        return None
    if isinstance(x, str):
        return {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}.get(x)
    return float(x)


def fmt(x, digits: int = 4) -> str:
    v = _num(x)
    if v is None:
        return "n/a"
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:.{digits}f}"


def fmt_signed(x, digits: int = 4) -> str:
    v = _num(x)
    if v is None or math.isnan(v) or math.isinf(v):
        return fmt(x, digits)
    return f"{v:+.{digits}f}"


def fmt_ci(lo, hi, digits: int = 4, signed: bool = False) -> str:
    f = fmt_signed if signed else fmt
    return f"[{f(lo, digits)}, {f(hi, digits)}]"


def fmt_p(p) -> str:
    v = _num(p)
    if v is None:
        return "n/a"
    return f"{v:.4f}" if v >= 0.001 else f"{v:.1e}"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A GitHub markdown table; pipes inside cells are escaped."""

    def cell(s) -> str:
        return str(s).replace("|", "\\|")

    lines = ["| " + " | ".join(cell(h) for h in headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    lines.extend("| " + " | ".join(cell(c) for c in row) + " |" for row in rows)
    return "\n".join(lines)


def git_head() -> str | None:
    import subprocess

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


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
