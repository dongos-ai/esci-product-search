"""`esci power`: the power table behind prereg.yaml, written to results/power.json and results/power.md.

What it does: measures the proxy SD_d of per-query paired differences on dev (cluster-aware,
stats.effective_sd) for three kinds of pair, for full-list nDCG, Irrelevant@4 and Exact-P@4:
- close: the L3 MiniLM-L6 and L12 cross-encoders when both exist, else the two zero-shot L2
  bi-encoders (provisional);
- far: L1-bm25-tuned against the better of the best L3 and the L4 comparator; until L1 exists,
  the weaker L2 against that system (provisional), bracketed above by closed-form random;
- seed: two seeds of one recipe (the L4 comparator group), the proxy for int8 vs fp32 and an
  optimistic bound for distilled vs twin.
Each SD_d becomes the MDD at n = 8,956 test queries for family 1 (Holm, m = 8, multiplier 3.58),
family 2 (fixed m = 2, 3.08) and unadjusted (2.80), and the smallest NI and TOST margins those tests
resolve. The secondary slice family gets the same at its test slice sizes, counted from the test
candidates' query text and source tag (not labels), including the negation-slice MDD and the
targeted fix's violation@1. The per-comparison rows map every pre-registered comparison to its
proxy. `--update-prereg` rewrites the generated block of prereg/prereg.yaml from these numbers.

Agent-written (2026-10-28). Dev SD_d only: no test label is read. The MDD decides whether a
comparison is worth running; it never decides a result (stats.mdd).
"""

from __future__ import annotations

import time

FAMILY1 = (
    # id, comparison, metric, test, proxy, alternative proxy, margin, protocol
    ("F1.1", "L7 (served) vs L1-bm25-tuned", "irrelevant@4", "superiority (two-sided)",
     "far", None, "0", "A"),
    ("F1.2", "L7 (served) vs L1-bm25-tuned", "ndcg", "superiority (two-sided)",
     "far", None, "0", "A"),
    ("F1.3", "L6 teacher vs best L3", "ndcg", "superiority (two-sided)",
     "far", "close", "0", "A"),
    ("F1.4", "L7 (served) vs L6 teacher", "ndcg", "non-inferiority (one-sided)",
     "close", "far", "delta_total", "A"),
    ("F1.5", "L7 (served) vs L4 comparator", "ndcg", "non-inferiority (one-sided)",
     "close", "far", "delta_total", "A"),
    ("F1.6", "distilled vs label-trained twin (matched design)", "ndcg",
     "difference (two-sided)", "close", "seed", "0", "A"),
    ("F1.7", "int8 vs fp32 (served student)", "ndcg", "equivalence (TOST)",
     "seed", "close", "delta_int8", "A"),
    ("F1.8", "fused retrieval vs tuned BM25", "dcg@10_lower", "difference (two-sided)",
     None, None, "0", "B"),
)
FAMILY2 = (
    ("F2.1", "fine-tuned vs zero-shot bi-encoder", "dcg@10_lower", "difference (two-sided)",
     None, None, "0", "B"),
    ("F2.2", "final pipeline vs tuned BM25", "dcg@10_lower", "difference (two-sided)",
     None, None, "0", "B"),
)
# Secondary slice family (Holm within, m = 4): slice key, test-count key, comparison, metric,
# test, proxy, margin.
SLICE_ROWS = (
    ("S1", "negation", "L7 vs L1-bm25-tuned on the negation slice (text.query_slices)", "ndcg",
     "non-inferiority (one-sided)", "far", "delta_total"),
    ("S2", "source:parse_pattern", "L7 vs L1-bm25-tuned on ESCI source parse_pattern", "ndcg",
     "non-inferiority (one-sided)", "far", "delta_total"),
    ("S3", "source:behavioral", "L7 vs L1-bm25-tuned on ESCI source behavioral", "ndcg",
     "non-inferiority (one-sided)", "far", "delta_total"),
    ("S4", "negation_checkable", "targeted fix vs the same system without it, violation@1",
     "violation@1", "superiority (two-sided)", "close", "0"),
)
TBD_NOTES = {
    "B": "TBD: needs Protocol B dev runs (DCG@10 lower bound per query) to measure SD_d",
}
PLAN_EST_L6_MINUS_L1 = 0.06  # plan 2.5, "(est.)"


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "power",
        help="proxy SD_d on dev, Holm-adjusted MDDs at the test n, smallest NI/TOST margins "
        "(results/power.json and .md)",
    )
    parser.add_argument("--n-test", type=int, default=8956, help="test queries (8,956)")
    parser.add_argument(
        "--update-prereg",
        action="store_true",
        help="also rewrite the generated power block of prereg/prereg.yaml",
    )
    parser.add_argument(
        "--max-minutes", type=float, default=None, help="stop cleanly (PARTIAL) after this long"
    )
    parser.set_defaults(func=_power)


class _Stop(Exception):
    pass


def _power(args) -> int:
    from esci_search import config, jobs
    from esci_search import reporting as rp

    started = time.perf_counter()
    budget = jobs.Budget(args.max_minutes)
    ctx = rp.load_context("dev")
    systems, warnings = rp.load_systems(ctx)
    cache = rp.ResultCache(config.artifacts_dir() / "reports" / "power-dev-cache.json")
    try:
        report = build_power(ctx, systems, warnings, cache, budget, n_test=args.n_test)
    except _Stop as stop:
        cache.flush()
        return jobs.report(False, f"power: {stop}; rerun the same command to resume")
    cache.flush()
    report["timing_seconds"] = round(time.perf_counter() - started, 1)
    json_path = rp.write_json(config.results_dir() / "power.json", report)
    md_path = rp.write_text(config.results_dir() / "power.md", render_markdown(report))
    print_summary(report)
    print(f"power: wrote {json_path} and {md_path}")
    if args.update_prereg:
        path = config.prereg_path()
        if update_prereg(path, prereg_block(report)):
            print(f"power: rewrote the generated power block of {path}")
        else:
            print(f"power: {path} has no generated power block; left unchanged")
            return 1
    return jobs.report(True, "power")


# ----------------------------------------------------------------------------------- compute


def test_counts(n_test: int) -> dict:
    """Test slice sizes from the test candidates' query text and source tag (no labels)."""
    from esci_search import text

    table = text.slice_table("test")
    if table.height != n_test:
        raise ValueError(f"test has {table.height} queries, expected {n_test}")
    counts = {"queries": table.height}
    for s in (*text.SLICES, "negation_checkable"):
        counts[s] = int(table[s].sum())
    for src, k in sorted(table["source"].fill_null("unknown").value_counts().iter_rows()):
        counts[f"source:{src}"] = int(k)
    return counts


def choose_pairs(values: dict, rungs: dict, refs: dict, groups: dict, sidecars: dict) -> dict:
    """The proxy pairs: {"close", "far", "far_upper", "seed"} -> {"a", "b", "provisional",
    "basis"}; a pair whose systems do not exist yet is absent."""
    from esci_search import reporting as rp

    def best(names):
        return max(names, key=lambda n: (values[n], n)) if names else None

    pairs: dict = {}
    l3 = [n for n in values if rungs[n] == "L3"]
    l3_l6 = [n for n in l3 if "minilm-l6" in n.lower()]
    l3_l12 = [n for n in l3 if "minilm-l12" in n.lower()]
    l2 = [n for n in values if rungs[n] == "L2"]
    if l3_l6 and l3_l12:
        pairs["close"] = {
            "a": best(l3_l12), "b": best(l3_l6), "provisional": False,
            "basis": "plan 2.6: the MiniLM-L6 and MiniLM-L12 cross-encoders (L3)",
        }
    elif {"L2-minilm-l12-zs", "L2-bge-small-zs"} <= set(values):
        pairs["close"] = {
            "a": "L2-bge-small-zs", "b": "L2-minilm-l12-zs", "provisional": True,
            "basis": "fallback until both L3 MiniLM cross-encoders exist: the two zero-shot "
            "L2 bi-encoders (plan 2.6)",
        }
    strong_candidates = [r for r in (refs.get("best_L3"), refs.get("L4")) if r]
    strong = best(strong_candidates)
    if refs.get("L1") and strong:
        pairs["far"] = {
            "a": strong, "b": refs["L1"], "provisional": False,
            "basis": "plan 2.6: tuned BM25 vs the stronger of the best L3 and the L4 comparator",
        }
    elif strong and l2:
        weak = min(l2, key=lambda n: (values[n], n))
        pairs["far"] = {
            "a": strong, "b": weak, "provisional": True,
            "basis": "until L1-bm25-tuned exists: the weaker zero-shot L2 vs the stronger of "
            "the best L3 and the L4 comparator. BM25 is expected to sit below L2, so the true "
            "far SD_d is likely larger; far_upper brackets it",
        }
        if rp.L0_SYSTEM in values:
            pairs["far_upper"] = {
                "a": strong, "b": rp.L0_SYSTEM, "provisional": True,
                "basis": "upper bracket for the far pair: closed-form random vs the same system",
            }
    for group in (rp.L4_COMPARATOR, rp.L4_ROBUSTNESS, *groups):
        members = groups.get(group)
        if not members or rp.recipe_issues({s: sidecars[n] for s, n in members.items()}):
            continue
        med = rp.median_seed({s: values[n] for s, n in members.items()})
        others = [members[s] for s in members if s != med]
        pairs["seed"] = {
            "a": members[med], "b": others, "provisional": False, "group": group,
            "basis": f"two seeds of one recipe ({group}): median-dev seed vs each other seed, "
            "the largest SD_d kept. Upper bound for int8 vs fp32 of one checkpoint; lower "
            "bound for distilled vs twin",
        }
        break
    return pairs


def build_power(ctx, systems, warnings, cache, budget, *, n_test: int) -> dict:
    import numpy as np

    from esci_search import reporting as rp
    from esci_search import text

    values = {n: float(r.frames[rp.PRIMARY_TABLE]["ndcg"].mean()) for n, r in systems.items()}
    rungs = {n: r.rung for n, r in systems.items()}
    sidecars = {n: r.sidecar for n, r in systems.items()}
    groups = rp.seed_groups(n for n in systems if n != rp.L0_SYSTEM)
    refs = rp.references(values, rungs)
    pairs = choose_pairs(values, rungs, refs, groups, sidecars)
    counts = test_counts(n_test)
    ms = tuple(sorted({1, *rp.FAMILY_M.values()}))
    clusters = ctx.clusters
    masks = rp.slice_masks(ctx.slices)
    masks["negation_checkable"] = ctx.slices["negation_checkable"].to_numpy().astype(bool)

    def arr(name, metric):
        return rp.metric_array(systems[name].frames[rp.PRIMARY_TABLE], metric)

    def rows_for(a, b, metric, mask=None, n=n_test, ms=ms):
        d = arr(a, metric) - arr(b, metric)
        cl = clusters
        if mask is not None:
            d, cl = d[mask], cl[mask]
        return rp.power_row(d, cl, n, ms=ms)

    out_pairs = {}
    for label, pair in pairs.items():
        bs = pair["b"] if isinstance(pair["b"], list) else [pair["b"]]
        metrics = {}
        for metric in (*rp.POWER_METRICS, "ndcg@10"):
            candidates = {b: rows_for(pair["a"], b, metric) for b in bs}
            worst = max(candidates, key=lambda b: candidates[b]["sd_d"])
            metrics[metric] = {**candidates[worst], "b": worst}
            if len(bs) > 1:
                metrics[metric]["sd_d_by_b"] = {b: r["sd_d"] for b, r in candidates.items()}
        out_pairs[label] = {**pair, "metrics": metrics}

    # Slices: the secondary family's NI rows (far pair), and every pair on the negation slice.
    slice_out = {}
    for key in ("negation", "number_unit", "long", "hard", "source:negations",
                "source:parse_pattern", "source:behavioral"):
        if key not in masks or key not in counts:
            continue
        mask = masks[key]
        by_pair = {}
        for label, pair in pairs.items():
            by_pair[label] = {}
            for m in rp.POWER_METRICS:
                b = out_pairs[label]["metrics"][m]["b"]  # the seed pair's widest b, overall
                by_pair[label][m] = {
                    **rows_for(pair["a"], b, m, mask=mask, n=counts[key], ms=(1, 4)),
                    "b": b,
                }
        slice_out[key] = {"n_dev": int(mask.sum()), "n_test": counts[key], "pairs": by_pair}

    # The targeted fix's metric: violation@1 on dev negation queries with a checkable term.
    violation = {"n_dev": int(masks["negation_checkable"].sum()),
                 "n_test": counts["negation_checkable"], "pairs": {}}
    status = text.catalog_cache_status()
    if not status["fresh"]:
        violation["skipped"] = f"cleaned catalog cache is stale ({status['reason']})"
    else:
        built = status.get("built") or {}
        catalog = f"{str(built.get('source_sha256'))[:12]}-{str(built.get('cleaning_sha256'))[:12]}"
        code = rp.code_sha256()
        cluster_of = dict(zip(ctx.query_ids.tolist(), clusters.tolist()))

        def flags(name):
            key = rp.cache_key("violation", systems[name].sha256, ctx.slices_sha[:16], catalog,
                               ctx.labels_sha[:16], code[:16])
            got = cache.get(key)
            if got is None:
                if budget.expired():
                    raise _Stop("time budget used")
                frame = text.negation_violations(systems[name].run, "dev", template="tbc", k=1)
                got = rp.jsonable({"query_ids": frame["query_id"].to_list(),
                                   "flags": frame["flagged@1"].cast(float).to_list()})
                cache.put(key, got)
            return got

        for label, pair in pairs.items():
            bs = pair["b"] if isinstance(pair["b"], list) else [pair["b"]]
            fa = flags(pair["a"])
            best_row = None
            for b in bs:
                fb = flags(b)
                if fa["query_ids"] != fb["query_ids"]:
                    raise ValueError("negation violation rows are not aligned")
                d = np.asarray(fa["flags"]) - np.asarray(fb["flags"])
                cl = np.asarray([cluster_of[q] for q in fa["query_ids"]])
                row = {**rp.power_row(d, cl, counts["negation_checkable"], ms=(1, 4)), "b": b}
                if best_row is None or row["sd_d"] > best_row["sd_d"]:
                    best_row = row
            violation["pairs"][label] = best_row

    comparisons = comparison_rows(out_pairs, slice_out, violation, n_test)
    return {
        "kind": "esci power",
        "generated_utc": rp.utc_now(),
        "git_head": rp.git_head(),
        "provenance": "agent-run (2026-10-28): src/esci_search/commands/power.py",
        "sd_source": "dev",
        "n_dev": int(ctx.query_ids.size),
        "n_dev_clusters": len(set(clusters.tolist())),
        "n_test": n_test,
        "alpha": rp.ALPHA,
        "power": rp.POWER,
        "gain_table": rp.PRIMARY_TABLE,
        "families": {
            "family1": {"m": rp.FAMILY_M["family1"], "alpha": rp.ALPHA},
            "family2": {"m": rp.FAMILY_M["family2"], "alpha": rp.ALPHA,
                        "note": "fixed joint registration: F2.1 and F2.2; TREC omitted"},
            "slices": {"m": rp.FAMILY_M["slices"], "alpha": rp.ALPHA},
        },
        "multipliers": rp.multipliers(ms),
        "formulas": {
            "mdd": "(z_{1-alpha/(2m)} + z_{power}) * SD_d / sqrt(n)  (stats.mdd)",
            "ni_margin_min": "(z_{1-alpha/m} + z_{power}) * SD_d / sqrt(n)  "
            "(stats.smallest_ni_margin; true difference 0)",
            "tost_margin_min": "(z_{1-alpha/m} + z_{(1+power)/2}) * SD_d / sqrt(n)  "
            "(stats.smallest_tost_margin; true difference 0)",
            "sd_d": "sqrt(K/(K-1) * sum_c (S_c - n_c * mean)^2 / n)  (stats.effective_sd, "
            "clusters = query_norm)",
        },
        "test_counts": counts,
        "exact_metric_n_test": {
            "value": n_test,
            "basis": "Exact-P@4 needs a judged Exact; every train and dev query has one "
            "(results/audit.json exact_share: queries_without_exact = 0), and the test count "
            "is sealed, so the planning n is all 8,956 test queries; the family read reports "
            "the realized n",
        },
        "pairs": out_pairs,
        "slices": slice_out,
        "violation@1": violation,
        "comparisons": comparisons,
        "margins": margin_feasibility(out_pairs),
        "references": refs,
        "warnings": warnings,
    }


def _proxy_value(out_pairs: dict, proxy: str | None, metric: str) -> dict | None:
    if proxy is None or proxy not in out_pairs:
        return None
    return out_pairs[proxy]["metrics"].get(metric)


def comparison_rows(out_pairs: dict, slice_out: dict, violation: dict, n_test: int) -> list:
    """One row per pre-registered comparison: its proxy SD_d, the Holm and unadjusted MDD, and
    the smallest margin its test resolves at the family's m."""
    from esci_search import reporting as rp
    from esci_search import stats

    rows = []
    for family, spec in (("family1", FAMILY1), ("family2", FAMILY2)):
        m = rp.FAMILY_M[family]
        for cid, comparison, metric, test, proxy, alt, margin, protocol in spec:
            row = {"family": family, "id": cid, "comparison": comparison, "metric": metric,
                   "test": test, "protocol": protocol, "margin": margin, "m": m, "n": n_test,
                   "proxy": proxy, "alternative_proxy": alt}
            p = _proxy_value(out_pairs, proxy, metric)
            if p is None:
                row["status"] = TBD_NOTES.get(protocol, f"TBD: proxy pair {proxy!r} not "
                                              "measured yet")
                rows.append(row)
                continue
            row.update(
                proxy_pair=f"{out_pairs[proxy]['a']} vs {p['b']}",
                provisional=out_pairs[proxy]["provisional"],
                sd_d=p["sd_d"],
                multiplier=stats.mdd_multiplier(m),
                mdd_holm=p["mdd"][f"m{m}"],
                mdd_unadjusted=p["mdd"]["m1"],
            )
            if "non-inferiority" in test:
                row["smallest_margin_holm"] = p["ni_margin_min"][f"m{m}"]
            elif "TOST" in test:
                row["smallest_margin_holm"] = p["tost_margin_min"][f"m{m}"]
            q = _proxy_value(out_pairs, alt, metric)
            if q is not None:
                row["alternative"] = {"pair": f"{out_pairs[alt]['a']} vs {q['b']}",
                                      "sd_d": q["sd_d"], "mdd_holm": q["mdd"][f"m{m}"]}
            row["status"] = "provisional proxy" if row["provisional"] else "measured proxy"
            rows.append(row)
    for cid, key, comparison, metric, test, proxy, margin in SLICE_ROWS:
        row = {"family": "slices", "id": cid, "slice": key, "comparison": comparison,
               "metric": metric, "test": test, "protocol": "A", "margin": margin, "m": 4,
               "proxy": proxy}
        if metric == "violation@1":
            p = violation["pairs"].get(proxy)
            row["n"] = violation["n_test"]
        else:
            p = slice_out.get(key, {}).get("pairs", {}).get(proxy, {}).get(metric)
            row["n"] = slice_out.get(key, {}).get("n_test")
        if p is None:
            row["status"] = f"TBD: proxy pair {proxy!r} not measured on this slice"
            rows.append(row)
            continue
        row.update(
            proxy_pair=f"{out_pairs[proxy]['a']} vs {p['b']}",
            provisional=out_pairs[proxy]["provisional"],
            n_dev=p["n_dev"],
            sd_d=p["sd_d"],
            multiplier=stats.mdd_multiplier(4),
            mdd_holm=p["mdd"]["m4"],
            mdd_unadjusted=p["mdd"]["m1"],
            status="provisional proxy" if out_pairs[proxy]["provisional"] else "measured proxy",
        )
        if "non-inferiority" in test:
            row["smallest_margin_holm"] = p["ni_margin_min"]["m4"]
            row["note"] = (
                "NI at the overall margin delta: 80% power needs a true difference of at least "
                "smallest_margin_holm - delta (L7 is expected to beat L1 here, so the NI row is "
                "powered when that expected gain exceeds this gap)"
            )
        rows.append(row)
    for row in rows:
        row.setdefault("label", rp.LABELS.get(row["metric"], row["metric"]))
    return rows


def margin_feasibility(out_pairs: dict) -> dict:
    """The margins that depend on later dev numbers, as formulas, and what the proxies say
    about when they become resolvable."""
    from esci_search import reporting as rp

    out = {
        "delta_total": "0.1 * (L6 - L1)_dev, full-list nDCG, linear_corrected (TBD-at-freeze)",
        "delta_distill": "0.75 * delta_total (TBD-at-freeze); dev gate, week 5",
        "delta_int8": "0.25 * delta_total (TBD-at-freeze); family 1, comparison 7 (TOST)",
        "plan_example": {
            "L6_minus_L1_dev_est": PLAN_EST_L6_MINUS_L1,
            "delta_total": 0.1 * PLAN_EST_L6_MINUS_L1,
            "delta_distill": 0.075 * PLAN_EST_L6_MINUS_L1,
            "delta_int8": 0.025 * PLAN_EST_L6_MINUS_L1,
        },
    }
    close = out_pairs.get("close", {}).get("metrics", {}).get("ndcg")
    seed = out_pairs.get("seed", {}).get("metrics", {}).get("ndcg")
    n = (close or seed or {}).get("n_test", rp.N_TEST)
    if close:
        ni8 = close["ni_margin_min"]["m8"]
        out["delta_total_resolvable"] = {
            "smallest_ni_margin_m8_close": ni8,
            "needs_L6_minus_L1_dev_at_least": 10 * ni8,
            "plan_example_resolvable": 0.1 * PLAN_EST_L6_MINUS_L1 >= ni8,
            "max_sd_d_for_plan_example": rp.max_sd_for_margin(
                0.1 * PLAN_EST_L6_MINUS_L1, n, 8, "ni"),
        }
    if seed:
        tost8 = seed["tost_margin_min"]["m8"]
        out["delta_int8_resolvable"] = {
            "smallest_tost_margin_m8_seed": tost8,
            "needs_L6_minus_L1_dev_at_least": 40 * tost8,
            "plan_example_resolvable": 0.025 * PLAN_EST_L6_MINUS_L1 >= tost8,
            "max_sd_d_for_plan_example": rp.max_sd_for_margin(
                0.025 * PLAN_EST_L6_MINUS_L1, n, 8, "tost"),
        }
    if close:
        dev_n = close["n_dev"]
        from esci_search import stats

        ni_dev = stats.smallest_ni_margin(close["sd_d"], dev_n, m=1)
        out["delta_distill_dev_gate"] = {
            "smallest_ni_margin_dev_m1_close": ni_dev,
            "n_dev": dev_n,
            "needs_L6_minus_L1_dev_at_least": ni_dev / 0.075,
        }
    return out


# ----------------------------------------------------------------------------------- render


def _recorded_family2_m(report: dict) -> int:
    """Render current or historical numbers at their recorded family size."""
    from esci_search import reporting as rp

    m = report.get("families", {}).get("family2", {}).get("m", rp.FAMILY_M["family2"])
    if type(m) is not int or m not in (2, 3) or any(
        row.get("m", m) != m for row in report.get("comparisons", [])
        if row.get("family") == "family2"
    ):
        raise ValueError("power snapshot has an inconsistent recorded family 2 size")
    return m


def render_markdown(report: dict) -> str:
    from esci_search import reporting as rp

    mult = report["multipliers"]
    family2_m = _recorded_family2_m(report)
    historical = family2_m != rp.FAMILY_M["family2"]
    lines = [
        "# Power table (proxy SD_d from dev)",
        "",
        (f"Generated {report['generated_utc']} by `uv run esci power` (git "
        f"{str(report.get('git_head'))[:12]}, agent-run). SD_d is the cluster-aware SD of "
        f"per-query paired differences on dev (n = {report['n_dev']:,} queries, "
        f"{report['n_dev_clusters']:,} query_norm clusters; stats.effective_sd), gain table "
        f"{report['gain_table']}. MDDs and margins are at the test n "
        f"(n = {report['n_test']:,} unless a row says otherwise), alpha = {report['alpha']} per "
        f"family, power = {report['power']}. The MDD decides whether a comparison is worth "
        "running; it never decides a result."),
        "",
        ("Historical planning snapshot: its Family 2 used m = " + str(family2_m)
         + "; recorded values are preserved. Current joint registration fixes Family 2 "
         "at 2 comparisons (F2.1 and F2.2), with TREC omitted."
         if historical else "Family 2 is fixed at 2 comparisons (F2.1 and F2.2); TREC is omitted."),
        "",
        "Formulas: " + "; ".join(f"{k} = {v}" for k, v in report["formulas"].items()) + ".",
        "",
        "## Multipliers",
        "",
        rp.md_table(["m", "z_{1-alpha/(2m)} + z_{0.8}", "Use"], [
            ["1", rp.fmt(mult["m1"]), "unadjusted"],
            [str(family2_m), rp.fmt(mult[f"m{family2_m}"]), "family 2 (recorded size)"],
            ["4", rp.fmt(mult["m4"]), "secondary slice family"],
            ["8", rp.fmt(mult["m8"]), "family 1"],
        ]),
        "",
        "## Proxy pairs",
        "",
    ]
    rows = []
    for label, pair in report["pairs"].items():
        b = pair["b"] if isinstance(pair["b"], str) else ", ".join(pair["b"])
        rows.append([label, pair["a"], b, "yes" if pair["provisional"] else "no",
                     pair["basis"]])
    lines.append(rp.md_table(["Pair", "a", "b", "Provisional", "Basis"], rows))
    lines += ["", "## SD_d and what it implies at n = 8,956", ""]
    rows = []
    for label, pair in report["pairs"].items():
        for metric, r in pair["metrics"].items():
            rows.append([
                label, rp.LABELS.get(metric, metric), f"{pair['a']} - {r['b']}",
                f"{r['n_dev']:,}", rp.fmt_signed(r["mean_diff"]), rp.fmt(r["sd_d"]),
                rp.fmt(r["sd_plain"]), rp.fmt(r["mdd"]["m1"]), rp.fmt(r["mdd"][f"m{family2_m}"]),
                rp.fmt(r["mdd"]["m8"]), rp.fmt(r["ni_margin_min"]["m1"]),
                rp.fmt(r["ni_margin_min"]["m8"]), rp.fmt(r["tost_margin_min"]["m8"]),
            ])
    lines.append(rp.md_table(
        ["Pair", "Metric", "Difference", "n dev", "Mean diff (dev)", "SD_d", "Plain SD",
         "MDD m=1", f"MDD m={family2_m}", "MDD m=8", "NI min m=1", "NI min m=8", "TOST min m=8"], rows))
    lines += [
        "",
        (f"Exact-P@4 planning n: {report['exact_metric_n_test']['value']:,} "
        f"({report['exact_metric_n_test']['basis']})."),
        "",
        "## Test slice sizes",
        "",
        "Counted from the test candidates' query text and ESCI source tag (no labels): "
        + ", ".join(f"{k} {v:,}" for k, v in report["test_counts"].items()) + ".",
        "",
        "## Slices",
        "",
    ]
    rows = []
    for key, sl in report["slices"].items():
        for label, by_metric in sl["pairs"].items():
            r = by_metric["ndcg"]
            ri = by_metric["irrelevant@4"]
            rows.append([key, label, f"{sl['n_dev']:,}", f"{sl['n_test']:,}", rp.fmt(r["sd_d"]),
                         rp.fmt(r["mdd"]["m1"]), rp.fmt(r["mdd"]["m4"]),
                         rp.fmt(r["ni_margin_min"]["m4"]), rp.fmt(ri["sd_d"]),
                         rp.fmt(ri["mdd"]["m4"])])
    lines.append(rp.md_table(
        ["Slice", "Pair", "n dev", "n test", "SD_d nDCG", "MDD m=1", "MDD m=4", "NI min m=4",
         "SD_d Irr@4", "MDD Irr@4 m=4"], rows))
    v = report["violation@1"]
    lines += ["", (f"Negation violation@1 (the targeted fix's metric): n dev {v['n_dev']}, "
              f"n test {v['n_test']} (negation queries with a checkable term)."), ""]
    if v.get("skipped"):
        lines.append(f"Skipped: {v['skipped']}.")
    else:
        rows = [[label, f"{r['b']}", rp.fmt_signed(r["mean_diff"]), rp.fmt(r["sd_d"]),
                 rp.fmt(r["mdd"]["m1"]), rp.fmt(r["mdd"]["m4"])]
                for label, r in v["pairs"].items()]
        lines.append(rp.md_table(["Pair", "b", "Mean diff (dev)", "SD_d", "MDD m=1",
                                  "MDD m=4"], rows))
    lines += ["", "## Pre-registered comparisons", ""]
    rows = []
    for c in report["comparisons"]:
        if "sd_d" not in c:
            rows.append([c["id"], c["comparison"], c["label"], c["test"], c.get("proxy") or "",
                         "", f"{c['m']}", "", "", "", c["status"]])
            continue
        alt = c.get("alternative")
        rows.append([
            c["id"], c["comparison"], c["label"], c["test"],
            f"{c['proxy']}: {c['proxy_pair']}", rp.fmt(c["sd_d"]),
            f"{c['m']} (n {c['n']:,})", rp.fmt(c["mdd_holm"]), rp.fmt(c["mdd_unadjusted"]),
            rp.fmt(c.get("smallest_margin_holm")) if c.get("smallest_margin_holm") else "",
            c["status"] + (f"; {c['alternative_proxy']} proxy SD_d {rp.fmt(alt['sd_d'])}, "
                           f"MDD {rp.fmt(alt['mdd_holm'])}" if alt else ""),
        ])
    lines.append(rp.md_table(
        ["ID", "Comparison", "Metric", "Test", "Proxy", "SD_d", "m (n)", "MDD Holm",
         "MDD unadj.", "Smallest margin (Holm)", "Status"], rows))
    mg = report["margins"]
    lines += ["", "## Margins that wait for dev numbers (TBD-at-freeze)", "",
              f"- delta_total = {mg['delta_total']}",
              f"- delta_distill = {mg['delta_distill']}",
              f"- delta_int8 = {mg['delta_int8']}",
              (f"- Plan example (L6 - L1 = {mg['plan_example']['L6_minus_L1_dev_est']} est.): "
              f"delta_total {rp.fmt(mg['plan_example']['delta_total'])}, delta_distill "
              f"{rp.fmt(mg['plan_example']['delta_distill'])}, delta_int8 "
              f"{rp.fmt(mg['plan_example']['delta_int8'])}.")]
    if "delta_total_resolvable" in mg:
        d = mg["delta_total_resolvable"]
        lines.append(
            f"- delta_total is resolvable for comparisons 4 and 5 (NI, m = 8, close-pair SD_d) "
            f"once it is at least {rp.fmt(d['smallest_ni_margin_m8_close'])}, i.e. when "
            f"(L6 - L1)_dev >= {rp.fmt(d['needs_L6_minus_L1_dev_at_least'])}. The plan example "
            f"is {'resolvable' if d['plan_example_resolvable'] else 'NOT resolvable'} "
            f"(it tolerates SD_d up to {rp.fmt(d['max_sd_d_for_plan_example'])})."
        )
    if "delta_int8_resolvable" in mg:
        d = mg["delta_int8_resolvable"]
        lines.append(
            f"- delta_int8 is resolvable for comparison 7 (TOST, m = 8, seed-pair SD_d as an "
            f"upper bound) once it is at least {rp.fmt(d['smallest_tost_margin_m8_seed'])}, "
            f"i.e. when (L6 - L1)_dev >= {rp.fmt(d['needs_L6_minus_L1_dev_at_least'])}. The "
            f"plan example is {'resolvable' if d['plan_example_resolvable'] else 'NOT resolvable'}"
            f" at the seed-pair SD_d (it tolerates SD_d(int8 - fp32) up to "
            f"{rp.fmt(d['max_sd_d_for_plan_example'])}); measure SD_d(int8 - fp32) on dev "
            "before freezing delta_int8."
        )
    if "delta_distill_dev_gate" in mg:
        d = mg["delta_distill_dev_gate"]
        lines.append(
            f"- The week-5 dev gate (student NI vs teacher at delta_distill, n = {d['n_dev']:,} "
            f"dev queries, m = 1) resolves margins down to "
            f"{rp.fmt(d['smallest_ni_margin_dev_m1_close'])}, i.e. (L6 - L1)_dev >= "
            f"{rp.fmt(d['needs_L6_minus_L1_dev_at_least'])}."
        )
    if report["warnings"]:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in report["warnings"]]
    return "\n".join(lines) + "\n"


def print_summary(report: dict) -> None:
    from esci_search import reporting as rp

    m = report["multipliers"]
    family2_m = _recorded_family2_m(report)
    if family2_m != rp.FAMILY_M["family2"]:
        print("power: Historical planning snapshot; recorded m3 retained, current Family 2 m2")
    print(f"power: n_test={report['n_test']}, multipliers m1 {m['m1']:.4f}, "
          f"m{family2_m} {m[f'm{family2_m}']:.4f}, "
          f"m8 {m['m8']:.4f}")
    for label, pair in report["pairs"].items():
        for metric in rp.POWER_METRICS:
            r = pair["metrics"][metric]
            print(f"  {label:9} {metric:13} {pair['a']} - {r['b']}: SD_d {r['sd_d']:.4f}, MDD "
                  f"m1 {r['mdd']['m1']:.4f} m{family2_m} {r['mdd'][f'm{family2_m}']:.4f} "
                  f"m8 {r['mdd']['m8']:.4f}, "
                  f"NI min m8 {r['ni_margin_min']['m8']:.4f}"
                  + (" (provisional)" if pair["provisional"] else ""))
    neg = report["slices"].get("negation")
    if neg:
        for label, by_metric in neg["pairs"].items():
            r = by_metric["ndcg"]
            print(f"  negation slice (n_test {neg['n_test']}), {label}: SD_d {r['sd_d']:.4f}, "
                  f"MDD m1 {r['mdd']['m1']:.4f} m4 {r['mdd']['m4']:.4f}")
    for w in report["warnings"]:
        print(f"  warning: {w}")


# ------------------------------------------------------------------------------- prereg block

BLOCK_BEGIN = "# >>> power-table (generated by `uv run esci power --update-prereg`; do not edit)"
BLOCK_END = "# <<< power-table"


def prereg_block(report: dict, indent: str = "  ") -> list[str]:
    """The power table as YAML lines (flow mappings written as JSON, which is valid YAML)."""
    import json

    from esci_search import reporting as rp

    def flow(obj) -> str:
        return json.dumps(rp.jsonable(obj), separators=(", ", ": "))

    def r6(x):
        return None if x is None else round(float(x), 6)

    lines = [
        f"source: {flow('results/power.json')}",
        f"generated_utc: {flow(report['generated_utc'])}",
        f"status: {flow('provisional until the L1, L3 and L6 dev runs land; frozen with this file')}",
        f"n_test: {report['n_test']}",
        f"alpha: {report['alpha']}",
        f"power: {report['power']}",
        "multipliers: " + flow({k: r6(v) for k, v in report["multipliers"].items()}),
        "test_counts: " + flow(report["test_counts"]),
        "proxies:",
    ]
    for label, pair in report["pairs"].items():
        lines.append(
            f"  {label}: "
            + flow({
                "a": pair["a"],
                "b": pair["b"],
                "provisional": pair["provisional"],
                "sd_d": {m: r6(r["sd_d"]) for m, r in pair["metrics"].items()},
            })
        )
    lines.append("rows:")
    for c in report["comparisons"]:
        row = {k: c.get(k) for k in ("id", "metric", "test", "proxy", "m", "n", "margin")}
        if "sd_d" in c:
            row.update(
                proxy_pair=c["proxy_pair"],
                provisional=c["provisional"],
                sd_d=r6(c["sd_d"]),
                mdd_holm=r6(c["mdd_holm"]),
                mdd_unadjusted=r6(c["mdd_unadjusted"]),
            )
            if c.get("smallest_margin_holm") is not None:
                row["smallest_margin_holm"] = r6(c["smallest_margin_holm"])
        else:
            row["status"] = c["status"]
        lines.append("  - " + flow(row))
    mg = report["margins"]
    feas = {}
    if "delta_total_resolvable" in mg:
        feas["delta_total_needs_L6_minus_L1_dev_at_least"] = r6(
            mg["delta_total_resolvable"]["needs_L6_minus_L1_dev_at_least"])
    if "delta_int8_resolvable" in mg:
        feas["delta_int8_needs_L6_minus_L1_dev_at_least"] = r6(
            mg["delta_int8_resolvable"]["needs_L6_minus_L1_dev_at_least"])
    if feas:
        lines.append("margin_feasibility: " + flow(feas))
    return [indent + line for line in lines]


def update_prereg(path, block: list[str]) -> bool:
    """Replace the lines between BLOCK_BEGIN and BLOCK_END in prereg.yaml; False if absent."""
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return False
    lines = path.read_text(encoding="utf-8").splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip() == BLOCK_BEGIN]
    ends = [i for i, line in enumerate(lines) if line.strip() == BLOCK_END]
    if len(starts) != 1 or len(ends) != 1 or ends[0] < starts[0]:
        return False
    new = lines[: starts[0] + 1] + block + lines[ends[0]:]
    tmp = path.with_name(path.name + ".part")
    tmp.write_text("\n".join(new) + "\n", encoding="utf-8")
    tmp.replace(path)
    return True
