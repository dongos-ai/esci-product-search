"""`esci text cache|slices|catalog|docs`: the cleaned catalog cache and the text layer's reports.

Agent-written (2026-10-28). `cache` is the one place that builds the 450 MB cleaned catalog
(text.product_frame never builds it implicitly). `slices` and `catalog` write
results/slices.json and results/text_catalog.json from the current rules; `docs` rewrites the
generated blocks of docs/fragments/slices.md and docs/study/text.md from those files and
results/negation_precision.json. Run them in that order after any change to text.py.
"""

from __future__ import annotations

import json


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "text", help="cleaned catalog cache, slice and catalog reports, generated doc tables"
    )
    actions = parser.add_subparsers(dest="text_action", required=True)
    cache = actions.add_parser(
        "cache", help="build the cleaned catalog cache if it is stale (about a minute)"
    )
    cache.add_argument("--rebuild", action="store_true", help="rebuild even if it is fresh")
    cache.add_argument(
        "--check", action="store_true", help="only report whether it is fresh; exit 1 if not"
    )
    cache.set_defaults(func=_cache)
    actions.add_parser(
        "slices", help="write results/slices.json (slice counts and the dev negation metric)"
    ).set_defaults(func=_slices)
    actions.add_parser(
        "catalog", help="write results/text_catalog.json (the counts behind the cleaning rules)"
    ).set_defaults(func=_catalog)
    actions.add_parser(
        "docs", help="rewrite the generated blocks of the slices fragment and the study guide"
    ).set_defaults(func=_docs)


def _cache(args) -> int:
    from esci_search import text

    status = text.catalog_cache_status()
    print(f"text: cache {'fresh' if status['fresh'] else 'stale'} ({status['reason']})")
    if args.check:
        return 0 if status["fresh"] else 1
    if args.rebuild or not status["fresh"]:
        frame = text.product_frame(rebuild=True)
        print(f"text: built {text.products_clean_path()} ({frame.height:,} rows)")
        print("text: rebuild every index or embedding made from the previous cleaned text")
    print(json.dumps(text.catalog_cache_status()["built"], indent=2))
    return 0


def _fresh_or_explain() -> bool:
    from esci_search import text

    status = text.catalog_cache_status()
    if not status["fresh"]:
        print(
            f"text: the cleaned catalog cache is stale ({status['reason']}); run `esci text cache`"
        )
    return status["fresh"]


def _slices(args) -> int:
    from esci_search import text

    if not _fresh_or_explain():
        return 1
    path = text.write_slices_report()
    report = json.loads(path.read_text(encoding="utf-8"))
    for split, entry in report["splits"].items():
        counts = ", ".join(f"{s} {entry[s]['n']:,}" for s in text.SLICES)
        print(f"{split:5} {entry['n_queries']:>6,} queries: {counts}")
    metric = report["negation_metric"]
    rates = metric["top1_violation_rate"]
    print(
        f"dev negation metric ({metric['template']}): {metric['scored_queries']} scored of "
        f"{metric['negation_queries']} negation queries; random top-1 {100 * rates['random']:.1f}%"
    )
    print(f"text: wrote {path}")
    return 0


def _catalog(args) -> int:
    from esci_search import text

    if not _fresh_or_explain():
        return 1
    path = text.write_catalog_facts()
    facts = json.loads(path.read_text(encoding="utf-8"))
    for name, field in facts["fields"].items():
        steps = ", ".join(f"{k} {v:,}" for k, v in field["changed_by_step"].items())
        print(f"{name:12} null {field['null']:>9,}  changed: {steps}")
    print(f"text: wrote {path}")
    return 0


def _docs(args) -> int:
    from esci_search import text

    for path in text.write_doc_blocks():
        print(f"text: updated {path}")
    return 0
