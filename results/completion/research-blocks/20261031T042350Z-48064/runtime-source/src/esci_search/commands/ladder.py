"""`esci ladder --split dev`: the Protocol A dev ladder, written to results/dev/ladder.{json,md}.

What it does: evaluates every Protocol A dev run file (runs.list_runs) against the dev labels with
evaluator.evaluate_frame under linear_corrected and reports, per system, full-list nDCG, nDCG@10,
the Irrelevant@4 rate and Exact-P@4 with 95% one-sample cluster-bootstrap CIs (clusters =
query_norm); multi-seed groups through stats.seed_summary with the median-dev seed named; paired
differences with cluster-bootstrap CIs against the reference rungs that exist (closed-form
random L0, L1-bm25-tuned, the best L3 on dev, the L4 comparator's median-dev seed); ablation 10
(all four gain tables and the corrected-minus-swapped gap, with rank inversions); per-slice
tables for the key systems (text.slice_table flags and the ESCI source tag, with sizes); the dev
negation violation rate; and the number of dev configurations tried where the sidecars say so.

Agent-written (2026-10-28). Dev only: a test metric exists only inside a ledgered read, so
`--split test` is refused. Bootstrap results are cached by content (run sha256, labels, code, B,
seed) in ESCI_DATA/artifacts/reports/, so `--max-minutes` stops cleanly with PARTIAL and the
next call resumes; DONE means results/dev/ladder.{json,md} were written.
"""

from __future__ import annotations

import itertools
import time

PAIRED_REFS = ("L0", "L1", "best_L3", "L4")
REF_TITLES = {
    "L0": "closed-form random (L0)",
    "L1": "tuned BM25 (L1-bm25-tuned)",
    "best_L3": "best L3 on dev",
    "L4": "L4 comparator, median-dev seed",
}


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "ladder",
        help="dev ladder: every Protocol A dev run with CIs, paired differences, seeds, the "
        "four gain tables, slices (results/dev/ladder.json and .md)",
    )
    parser.add_argument(
        "--split",
        default="dev",
        choices=("dev", "train", "test"),
        help="dev only; train and test are refused (test metrics exist only in ledgered reads)",
    )
    parser.add_argument(
        "--systems", nargs="*", default=None, help="only these systems (default: every dev run)"
    )
    parser.add_argument("--B", type=int, default=10_000, help="bootstrap replicates (10,000)")
    parser.add_argument(
        "--max-minutes", type=float, default=None, help="stop cleanly (PARTIAL) after this long"
    )
    parser.add_argument(
        "--no-negation",
        action="store_true",
        help="skip the negation violation rate (it reads the cleaned catalog cache)",
    )
    parser.set_defaults(func=_ladder)


class _Stop(Exception):
    """The time budget ran out between two cached items."""


def _ladder(args) -> int:
    if args.split != "dev":
        print(
            f"ladder: refused --split {args.split}. The ladder is a dev table: test metrics are "
            "computed only inside a ledgered read (anchor-read or a family read), and train is "
            "for fitting."
        )
        return 2

    from esci_search import config, jobs
    from esci_search import reporting as rp

    started = time.perf_counter()
    budget = jobs.Budget(args.max_minutes)
    ctx = rp.load_context("dev")
    systems, warnings = rp.load_systems(ctx, names=args.systems)
    if not any(not s.synthetic for s in systems.values()):
        print("ladder: no Protocol A dev run files to evaluate")
        return 1
    cache = rp.ResultCache(config.artifacts_dir() / "reports" / "ladder-dev-cache.json")
    try:
        report = build_report(ctx, systems, warnings, cache, budget, B=args.B,
                              negation=not args.no_negation)
    except _Stop as stop:
        cache.flush()
        return jobs.report(False, f"ladder: {stop}; rerun the same command to resume")
    cache.flush()
    report["timing_seconds"] = round(time.perf_counter() - started, 1)
    out = config.results_dir() / "dev"
    json_path = rp.write_json(out / "ladder.json", report)
    md_path = rp.write_text(out / "ladder.md", render_markdown(report))
    print_summary(report)
    print(f"ladder: wrote {json_path} and {md_path}")
    return jobs.report(True, f"ladder: {len(report['systems'])} systems")


# ----------------------------------------------------------------------------------- compute


def build_report(ctx, systems, warnings, cache, budget, *, B: int, seed: int = 0,
                 negation: bool = True) -> dict:
    """Every number in ladder.json. Raises _Stop when the budget expires before an uncached
    bootstrap; whatever finished is in the cache."""
    from esci_search import reporting as rp

    code = rp.code_sha256()
    base = (ctx.labels_sha[:16], code[:16], f"B{B}", f"seed{seed}")
    clusters = ctx.clusters
    primary = {name: rec.frames[rp.PRIMARY_TABLE] for name, rec in systems.items()}
    values = {name: float(frame["ndcg"].mean()) for name, frame in primary.items()}
    rungs = {name: rec.rung for name, rec in systems.items()}
    groups = rp.seed_groups(n for n in systems if n != rp.L0_SYSTEM)
    refs = rp.references(values, rungs)
    reps = rp.representatives(values, rungs)
    key_systems = list(dict.fromkeys(list(reps.values()) + [r for r in refs.values() if r]))
    key_systems.sort(key=lambda n: (rungs[n], n))
    done = {"n": 0}

    def cached(key: str, compute):
        got = cache.get(key)
        if got is None:
            if budget.expired():
                raise _Stop(f"time budget used; {done['n']} results computed this call")
            got = rp.jsonable(compute())
            cache.put(key, got)
            done["n"] += 1
        return got

    def arr(name: str, metric: str, table: str = rp.PRIMARY_TABLE):
        return rp.metric_array(systems[name].frames[table], metric)

    # Per system: headline metrics with one-sample CIs, and the linear corrected-minus-swapped gap.
    summaries = {}
    for name, rec in systems.items():
        summaries[name] = cached(
            rp.cache_key("summary", rec.sha256, *base),
            lambda name=name: {
                **{m: rp.summarize(arr(name, m), clusters, B=B, seed=seed) for m in rp.HEADLINE},
                "gap_linear": rp.paired(
                    arr(name, "ndcg", "linear_corrected"),
                    arr(name, "ndcg", "linear_swapped"),
                    clusters,
                    B=B,
                    seed=seed,
                ),
            },
        )

    # Paired differences against each reference rung that exists.
    paired: dict = {}
    for label in PAIRED_REFS:
        ref = refs.get(label)
        if ref is None:
            continue
        paired[label] = {}
        for name, rec in systems.items():
            if name == ref:
                continue
            paired[label][name] = {
                m: cached(
                    rp.cache_key("paired", rec.sha256, systems[ref].sha256, m, *base),
                    lambda name=name, m=m, ref=ref: rp.paired(
                        arr(name, m), arr(ref, m), clusters, B=B, seed=seed
                    ),
                )
                for m in rp.HEADLINE
            }

    # Per-slice tables for the key systems, and slice-wise differences against tuned BM25.
    masks = rp.slice_masks(ctx.slices)
    slice_tables = {}
    for name in key_systems:
        slice_tables[name] = cached(
            rp.cache_key("slices", systems[name].sha256, ctx.slices_sha[:16], *base),
            lambda name=name: {
                s: {
                    m: rp.summarize(arr(name, m)[mask], clusters[mask], B=B, seed=seed)
                    for m in rp.HEADLINE
                }
                for s, mask in masks.items()
            },
        )
    slice_paired = {}
    l1 = refs.get("L1")
    if l1:
        for name in key_systems:
            if name == l1:
                continue
            slice_paired[name] = cached(
                rp.cache_key(
                    "slice_paired", systems[name].sha256, systems[l1].sha256,
                    ctx.slices_sha[:16], *base,
                ),
                lambda name=name: {
                    s: {
                        m: rp.paired(arr(name, m)[mask], arr(l1, m)[mask], clusters[mask],
                                     B=B, seed=seed)
                        for m in ("ndcg", "irrelevant@4")
                    }
                    for s, mask in masks.items()
                },
            )

    violation = negation_section(ctx, systems, key_systems, refs, cached, base, B, seed) if (
        negation
    ) else {"skipped": "--no-negation"}

    # Seed groups: the seed rule on each metric and on each effect against a reference.
    seeds_out = {}
    for group, members in groups.items():
        by_metric = {
            m: rp.seed_block({s: summaries[n][m]["mean"] for s, n in members.items()})
            for m in rp.HEADLINE
        }
        med = rp.median_seed({s: values[n] for s, n in members.items()})
        effects = {}
        for label, ref in refs.items():
            if ref is None or ref in members.values() or label not in paired:
                continue
            effects[label] = {
                m: rp.seed_block({s: paired[label][n][m]["diff"] for s, n in members.items()})
                for m in rp.HEADLINE
            }
        issues = rp.recipe_issues({s: systems[n].sidecar for s, n in members.items()})
        if issues:
            warnings.append(
                f"seed group {group} may mix recipes ({'; '.join(issues)}): its seed summary and "
                "median-dev seed are not meaningful until every seed comes from one recipe"
            )
        vs_groups = {}
        for other, other_members in groups.items():
            if other == group:
                continue
            common = sorted(set(members) & set(other_members))
            if len(common) < 2 or rungs[other_members[common[0]]] != rungs[members[med]]:
                continue
            vs_groups[other] = {
                m: rp.seed_block(
                    {
                        s: summaries[members[s]][m]["mean"] - summaries[other_members[s]][m]["mean"]
                        for s in common
                    }
                )
                for m in rp.HEADLINE
            }
        seeds_out[group] = {
            "rung": rungs[members[med]],
            "seeds": {str(s): n for s, n in members.items()},
            "median_dev_seed": {"seed": med, "system": members[med], "rule": rp.MEDIAN_SEED_RULE},
            "recipe_consistent": not issues,
            "recipe_issues": issues,
            "metrics": by_metric,
            "effects_vs_references": effects,
            "effects_vs_groups_seed_matched": vs_groups,
            "role": (
                "pre-registered L4 comparator (carve, no 400-query holdout)"
                if group == rp.L4_COMPARATOR
                else "robustness rows (carve with the recipe's 400-query holdout)"
                if group == rp.L4_ROBUSTNESS
                else None
            ),
        }

    systems_out = {}
    for name, rec in systems.items():
        tables = {
            metric: {t: float(rec.frames[t][metric].mean()) for t in rp.TABLES}
            for metric in ("ndcg", "ndcg@10")
        }
        parsed = rp.parse_system(name, rec.rung)
        systems_out[name] = {
            "rung": rec.rung,
            "group": parsed.group if parsed.group in groups else None,
            "seed": parsed.seed,
            "sha256": rec.sha256,
            "sidecar_sha256": rec.sidecar.get("sha256"),
            "synthetic": rec.synthetic,
            "created_utc": rec.sidecar.get("created_utc"),
            "description": rec.sidecar.get("description"),
            "dev_configs": rp.dev_configs(name, rec.rung, rec.sidecar),
            "metrics": {m: summaries[name][m] for m in rp.HEADLINE},
            "gain_tables": {
                **tables,
                "gap_linear": summaries[name]["gap_linear"],
                "gap_exp": tables["ndcg"]["exp_corrected"] - tables["ndcg"]["exp_swapped"],
                "gap_linear@10": tables["ndcg@10"]["linear_corrected"]
                - tables["ndcg@10"]["linear_swapped"],
            },
        }

    return {
        "kind": "esci ladder",
        "split": "dev",
        "protocol": "A",
        "generated_utc": rp.utc_now(),
        "git_head": rp.git_head(),
        "provenance": "agent-run (2026-10-28): src/esci_search/commands/ladder.py",
        "gain_table": rp.PRIMARY_TABLE,
        "n_queries": int(ctx.query_ids.size),
        "n_clusters": len(set(ctx.clusters.tolist())),
        "n_judgments": ctx.n_judgments,
        "bootstrap": {
            "B": B,
            "seed": seed,
            "clusters": "query_norm (normalized query)",
            "one_sample": "stats.cluster_bootstrap_mean, 95% percentile CI (descriptive)",
            "paired": "stats.cluster_paired_bootstrap, 95% CI (shift and studentized hull), "
            "two-sided p for no difference",
        },
        "references": refs,
        "representatives": reps,
        "key_systems": key_systems,
        "systems": dict(sorted(systems_out.items(), key=lambda kv: (kv[1]["rung"], kv[0]))),
        "seed_groups": seeds_out,
        "paired": paired,
        "gain_table_ablation": gain_ablation(systems_out, key_systems),
        "slices": {
            "definitions": {
                "negation": "text.query_slices: negations(query) finds a negated content word",
                "number_unit": "a number with a unit, a dimension, a price, a size or an age",
                "long": "n_tokens(query) >= 6 (dev 90th percentile)",
                "hard": "negation or number_unit or long (plan 2.1 hard-segment trigger)",
                "not_hard": "complement of hard",
                "source:*": "the ESCI query source tag (shopping_queries_dataset_sources)",
            },
            "sizes": {s: int(mask.sum()) for s, mask in masks.items()},
            "systems": slice_tables,
            "paired_vs_L1": slice_paired or None,
        },
        "negation_violation": violation,
        "warnings": warnings,
        "cache": {"new_results": done["n"]},
    }


def negation_section(ctx, systems, key_systems, refs, cached, base, B, seed) -> dict:
    """The dev negation violation rate (text.negation_violations, template tbc, k = 1) for the
    key systems, with CIs and paired differences against the references on the same queries."""
    import numpy as np

    from esci_search import reporting as rp
    from esci_search import text

    status = text.catalog_cache_status()
    if not status["fresh"]:
        return {"skipped": f"cleaned catalog cache is stale ({status['reason']})"}
    built = status.get("built") or {}
    catalog = f"{str(built.get('source_sha256'))[:12]}-{str(built.get('cleaning_sha256'))[:12]}"
    cluster_of = dict(zip(ctx.query_ids.tolist(), ctx.clusters.tolist()))
    names = list(dict.fromkeys(key_systems + [r for r in refs.values() if r]))

    def flags_of(name):
        frame = text.negation_violations(systems[name].run, "dev", template="tbc", k=1)
        return {
            "query_ids": frame["query_id"].to_list(),
            "flags": frame["flagged@1"].cast(float).to_list(),
        }

    flags = {
        name: cached(
            rp.cache_key("violation", systems[name].sha256, ctx.slices_sha[:16], catalog,
                         *base[:2]),
            lambda name=name: flags_of(name),
        )
        for name in names
    }
    qids = flags[names[0]]["query_ids"]
    for name in names:
        if flags[name]["query_ids"] != qids:
            raise ValueError(f"{name}: negation violation rows are not aligned")
    cl = np.asarray([cluster_of[q] for q in qids])
    per_system = {
        name: cached(
            rp.cache_key("violation_ci", systems[name].sha256, ctx.slices_sha[:16], catalog,
                         *base),
            lambda name=name: rp.summarize(np.asarray(flags[name]["flags"]), cl, B=B,
                                           seed=seed),
        )
        for name in names
    }
    paired = {}
    for label, ref in refs.items():
        if ref is None:
            continue
        paired[label] = {
            name: cached(
                rp.cache_key("violation_paired", systems[name].sha256, systems[ref].sha256,
                             ctx.slices_sha[:16], catalog, *base),
                lambda name=name, ref=ref: rp.paired(
                    np.asarray(flags[name]["flags"]), np.asarray(flags[ref]["flags"]), cl,
                    B=B, seed=seed,
                ),
            )
            for name in names
            if name != ref
        }
    return {
        "definition": "share of dev negation queries with a checkable negated term whose "
        "top-1 product (doc_text template tbc) mentions one; tie-aware (evaluator.evaluate_flags "
        "via text.negation_violations); lower is better",
        "n_scored": len(qids),
        "systems": per_system,
        "paired": paired,
    }


def gain_ablation(systems_out: dict, key_systems: list[str]) -> dict:
    """Ablation 10: does the S/C swap change any conclusion? Rank inversions between the
    corrected and swapped tables, and the key systems' consecutive deltas under each table."""
    from esci_search import reporting as rp

    names = list(systems_out)
    ndcg = {n: systems_out[n]["gain_tables"]["ndcg"] for n in names}
    inversions = {}
    for kind, (corr, swap) in {
        "linear": ("linear_corrected", "linear_swapped"),
        "exp": ("exp_corrected", "exp_swapped"),
    }.items():
        flips = []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                dc = ndcg[a][corr] - ndcg[b][corr]
                ds = ndcg[a][swap] - ndcg[b][swap]
                if dc * ds < 0:
                    flips.append({"a": a, "b": b, "diff_corrected": dc, "diff_swapped": ds})
        inversions[kind] = flips
    keys = set(key_systems)
    key_inversions = {
        kind: [f for f in flips if f["a"] in keys and f["b"] in keys]
        for kind, flips in inversions.items()
    }
    ordered = sorted(key_systems, key=lambda n: ndcg[n]["linear_corrected"])
    deltas = []
    for lo, hi in itertools.pairwise(ordered):
        deltas.append(
            {
                "higher": hi,
                "lower": lo,
                **{f"delta_{t}": ndcg[hi][t] - ndcg[lo][t] for t in rp.TABLES},
            }
        )
    gaps = [systems_out[n]["gain_tables"]["gap_linear"]["diff"] for n in names]
    return {
        "question": "how big is the S/C swap compared with the method deltas (plan 2.6, 10)",
        "gap_linear_range": [min(gaps), max(gaps)] if gaps else None,
        "rank_inversions": inversions,
        "rank_inversions_key_systems": key_inversions,
        "key_system_deltas": deltas,
    }


# ----------------------------------------------------------------------------------- render


def _metric_cell(summary: dict, digits: int = 4) -> str:
    from esci_search import reporting as rp

    if summary.get("mean") is None:
        return "n/a"
    return f"{rp.fmt(summary['mean'], digits)} {rp.fmt_ci(summary['ci_low'], summary['ci_high'], digits)}"


def _diff_cell(p: dict, digits: int = 4) -> str:
    from esci_search import reporting as rp

    if p is None or p.get("diff") is None:
        return "n/a"
    return (
        f"{rp.fmt_signed(p['diff'], digits)} "
        f"{rp.fmt_ci(p['ci_low'], p['ci_high'], digits, signed=True)}"
    )


def render_markdown(report: dict) -> str:
    """results/dev/ladder.md from ladder.json's content."""
    from esci_search import reporting as rp

    systems = report["systems"]
    refs = report["references"]
    boot = report["bootstrap"]
    lines = [
        "# Dev ladder (Protocol A)",
        "",
        (f"Generated {report['generated_utc']} by `uv run esci ladder --split dev` "
        f"(git {str(report.get('git_head'))[:12]}, agent-run). Split: dev, "
        f"n = {report['n_queries']:,} queries ({report['n_clusters']:,} normalized-query "
        f"clusters), {report['n_judgments']:,} judged pairs. Gain table: "
        f"{report['gain_table']} (E 1, S 0.1, C 0.01, I 0). Every metric is tie-aware "
        "(evaluator.evaluate_frame); Irrelevant@4 is the probability that the top 4 holds an "
        "Irrelevant item (lower is better)."),
        "",
        (f"CIs: 95%, cluster bootstrap over query_norm, B = {boot['B']:,}, seed {boot['seed']}; "
        "one-sample CIs are percentile intervals (stats.cluster_bootstrap_mean); paired "
        "differences use stats.cluster_paired_bootstrap. These are dev numbers: tuned systems "
        "carry selection optimism, and nothing here is a test result or a gate."),
        "",
        ("L0-random is closed-form random: an in-memory all-tied run over the judged candidates, "
        "which the tie-aware evaluator scores at exactly the closed-form expectation."),
        "",
        "## Systems",
        "",
    ]
    rows = []
    for name, s in systems.items():
        m = s["metrics"]
        ex = m["exact_p@4"]
        cfg = s["dev_configs"]
        rows.append(
            [
                name,
                s["rung"],
                "" if s["seed"] is None else str(s["seed"]),
                _metric_cell(m["ndcg"]),
                _metric_cell(m["ndcg@10"]),
                _metric_cell(m["irrelevant@4"]),
                f"{_metric_cell(ex)} ({ex['n_excluded']} excl.)",
                "n/a" if cfg["n"] is None else str(cfg["n"]),
            ]
        )
    lines.append(
        rp.md_table(
            ["System", "Rung", "Seed", "nDCG [95% CI]", "nDCG@10 [95% CI]",
             "Irrelevant@4 [95% CI]", "Exact-P@4 [95% CI] (queries excluded)", "Dev configs"],
            rows,
        )
    )
    lines += ["", "Dev configurations tried (source):", ""]
    for name, s in systems.items():
        cfg = s["dev_configs"]
        lines.append(f"- {name}: {'n/a' if cfg['n'] is None else cfg['n']} ({cfg['source']})")

    lines += ["", "## References", ""]
    for label, ref in refs.items():
        lines.append(f"- {REF_TITLES[label]}: {ref or 'not present yet'}")
    lines.append(f"- Key systems (one per rung; slices and the negation rate): "
                 f"{', '.join(report['key_systems'])}")

    if report["seed_groups"]:
        lines += ["", "## Seed groups", "", f"Median-dev seed rule: {rp.MEDIAN_SEED_RULE}.", ""]
        rows = []
        for group, g in report["seed_groups"].items():
            for metric in rp.HEADLINE:
                b = g["metrics"][metric]
                vals = ", ".join(f"s{k} {rp.fmt(v, 6)}" for k, v in b["values"].items())
                rows.append(
                    [group, rp.LABELS[metric], vals, rp.fmt(b.get("mean"), 6),
                     rp.fmt(b.get("sd"), 6), rp.fmt(b.get("se"), 6)]
                )
        lines.append(rp.md_table(["Group", "Metric", "Per seed", "Mean", "SD", "SE"], rows))
        lines.append("")
        for group, g in report["seed_groups"].items():
            med = g["median_dev_seed"]
            role = f" ({g['role']})" if g.get("role") else ""
            mixed = (
                "" if g["recipe_consistent"]
                else f" **Mixed recipes, not meaningful yet:** {'; '.join(g['recipe_issues'])}"
            )
            lines.append(
                f"- {group}{role}: median-dev seed s{med['seed']} = {med['system']}.{mixed}"
            )
        rows = []
        for group, g in report["seed_groups"].items():
            for other, eff in g.get("effects_vs_groups_seed_matched", {}).items():
                for metric in rp.HEADLINE:
                    b = eff[metric]
                    vals = ", ".join(f"s{k} {rp.fmt_signed(v, 5)}" for k, v in b["values"].items())
                    rows.append(
                        [f"{group} - {other}", rp.LABELS[metric], vals,
                         rp.fmt_signed(b.get("mean"), 5), rp.fmt(b.get("se"), 5),
                         str(b.get("sign_consistent")), str(b.get("claim"))]
                    )
        if rows:
            lines += [
                "",
                ("Seed-matched group differences (seed k of one group minus seed k of the other, "
                "dev means; both arms' seed noise is in the SE):"),
                "",
                rp.md_table(["Groups", "Metric", "Per seed", "Mean", "Seed SE",
                             "Sign-consistent", "Claim"], rows),
            ]
        rows = []
        for group, g in report["seed_groups"].items():
            for label, eff in g["effects_vs_references"].items():
                for metric in ("ndcg", "irrelevant@4"):
                    b = eff[metric]
                    rows.append(
                        [group, refs[label], rp.LABELS[metric], rp.fmt_signed(b.get("mean"), 5),
                         rp.fmt(b.get("se"), 5), str(b.get("sign_consistent")),
                         str(b.get("claim"))]
                    )
        if rows:
            lines += [
                "",
                ("Seed rule on effects (seed minus reference, dev): a procedure-level claim needs "
                "k >= 3, every seed on the mean's side, and |mean| > 2 seed-SEs "
                "(stats.seed_summary)."),
                "",
                rp.md_table(["Group", "Reference", "Metric", "Mean effect", "Seed SE",
                             "Sign-consistent", "Claim"], rows),
            ]

    for label in PAIRED_REFS:
        if label not in report["paired"]:
            continue
        ref = refs[label]
        lines += ["", f"## Paired differences vs {ref} ({REF_TITLES[label]})", "",
                  "System minus reference on the same dev queries; 95% CI; two-sided p.", ""]
        rows = []
        for name, by_metric in report["paired"][label].items():
            rows.append(
                [name]
                + [_diff_cell(by_metric[m]) for m in rp.HEADLINE]
                + [rp.fmt_p(by_metric["ndcg"].get("p_value")),
                   rp.fmt(by_metric["ndcg"].get("sd_d"), 4)]
            )
        lines.append(
            rp.md_table(
                ["System", "nDCG diff [95% CI]", "nDCG@10 diff", "Irrelevant@4 diff",
                 "Exact-P@4 diff", "p (nDCG)", "SD_d (nDCG)"],
                rows,
            )
        )

    ab = report["gain_table_ablation"]
    lines += ["", "## Ablation 10: the four gain tables", "",
              ("Full-list nDCG under each table; gap = corrected minus swapped. The linear gap's "
              "CI is a paired bootstrap of the same run under the two tables."), ""]
    rows = []
    for name, s in systems.items():
        g = s["gain_tables"]
        rows.append(
            [name]
            + [rp.fmt(g["ndcg"][t]) for t in rp.TABLES]
            + [_diff_cell(g["gap_linear"]), rp.fmt_signed(g["gap_exp"]),
               rp.fmt_signed(g["gap_linear@10"])]
        )
    lines.append(
        rp.md_table(
            ["System", "linear_corrected", "linear_swapped", "exp_corrected", "exp_swapped",
             "Gap, linear [95% CI]", "Gap, exp", "Gap, linear, nDCG@10"],
            rows,
        )
    )
    inv = ab["rank_inversions"]
    key_inv = ab["rank_inversions_key_systems"]
    lines += ["", (f"Pairs of systems whose order flips between the corrected and swapped tables: "
              f"linear {len(inv['linear'])}, exponential {len(inv['exp'])} (among the key "
              f"systems: linear {len(key_inv['linear'])}, exponential {len(key_inv['exp'])}).")]
    for kind in ("linear", "exp"):
        for f in inv[kind]:
            lines.append(
                f"- {kind}: {f['a']} vs {f['b']}: {rp.fmt_signed(f['diff_corrected'], 6)} "
                f"corrected, {rp.fmt_signed(f['diff_swapped'], 6)} swapped"
            )
    if ab["key_system_deltas"]:
        lines += ["", "Consecutive key-system deltas under each table (higher minus lower):", ""]
        rows = [
            [f"{d['higher']} - {d['lower']}"] + [rp.fmt_signed(d[f"delta_{t}"]) for t in rp.TABLES]
            for d in ab["key_system_deltas"]
        ]
        lines.append(rp.md_table(["Pair"] + list(rp.TABLES), rows))

    sl = report["slices"]
    lines += ["", "## Slices (key systems)", "",
              "Slice sizes on dev (queries): "
              + ", ".join(f"{k} {v:,}" for k, v in sl["sizes"].items()) + ".", ""]
    for name, by_slice in sl["systems"].items():
        lines += [f"### {name}", ""]
        rows = []
        for s, by_metric in by_slice.items():
            rows.append(
                [s, f"{sl['sizes'][s]:,}"]
                + [_metric_cell(by_metric[m]) for m in rp.HEADLINE]
            )
        lines.append(rp.md_table(["Slice", "n", "nDCG", "nDCG@10", "Irrelevant@4",
                                  "Exact-P@4"], rows))
        lines.append("")
    if sl.get("paired_vs_L1"):
        lines += ["### Slice-wise differences vs tuned BM25", ""]
        rows = []
        for name, by_slice in sl["paired_vs_L1"].items():
            for s, by_metric in by_slice.items():
                rows.append([name, s, _diff_cell(by_metric["ndcg"]),
                             _diff_cell(by_metric["irrelevant@4"])])
        lines.append(rp.md_table(["System", "Slice", "nDCG diff", "Irrelevant@4 diff"], rows))
        lines.append("")

    neg = report["negation_violation"]
    lines += ["## Negation violation rate (dev)", ""]
    if "skipped" in neg:
        lines.append(f"Skipped: {neg['skipped']}.")
    else:
        lines += [f"{neg['definition']}. n = {neg['n_scored']} scored queries.", ""]
        rows = [[name, _metric_cell(s)] for name, s in neg["systems"].items()]
        lines.append(rp.md_table(["System", "Violation@1 [95% CI]"], rows))
        for label, by_name in neg["paired"].items():
            lines += ["", f"Paired vs {refs[label]}:", ""]
            rows = [[name, _diff_cell(p), rp.fmt_p(p.get("p_value"))]
                    for name, p in by_name.items()]
            lines.append(rp.md_table(["System", "Diff [95% CI]", "p"], rows))

    if report["warnings"]:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in report["warnings"]]
    lines += ["", "## Run files", ""]
    rows = [[name, s["sha256"][:16], str(s.get("created_utc") or "")]
            for name, s in systems.items()]
    lines.append(rp.md_table(["System", "sha256 (first 16)", "Sidecar created (UTC)"], rows))
    return "\n".join(lines) + "\n"


def print_summary(report: dict) -> None:
    from esci_search import reporting as rp

    print(f"dev ladder, n={report['n_queries']} queries, {report['gain_table']}, "
          f"B={report['bootstrap']['B']}")
    print(f"  {'system':26} {'nDCG':>8} {'95% CI':>19} {'Irr@4':>8} {'ExactP@4':>9} "
          f"{'gap(lin)':>9}")
    for name, s in report["systems"].items():
        m = s["metrics"]
        print(
            f"  {name:26} {rp.fmt(m['ndcg']['mean']):>8} "
            f"{rp.fmt_ci(m['ndcg']['ci_low'], m['ndcg']['ci_high']):>19} "
            f"{rp.fmt(m['irrelevant@4']['mean']):>8} {rp.fmt(m['exact_p@4']['mean']):>9} "
            f"{rp.fmt_signed(s['gain_tables']['gap_linear']['diff']):>9}"
        )
    for group, g in report["seed_groups"].items():
        print(f"  seed group {group}: median-dev seed {g['median_dev_seed']['system']}")
    for w in report["warnings"]:
        print(f"  warning: {w}")
