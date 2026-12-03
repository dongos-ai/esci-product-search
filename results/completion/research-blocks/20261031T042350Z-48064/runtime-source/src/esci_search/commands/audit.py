"""`esci audit`: compute the week-1 data audit and write results/audit.{json,md}.

Agent-written (2026-10-28). Also writes docs/fragments/audit.md (the README's Data section) and
ESCI_DATA/artifacts/catalog/dup_clusters.parquet. Without --include-test it never touches the test
labels; with it, it reads them once through the ledger (purpose stats:test-label-mix), last. A
second --include-test run does not read again while results/audit.json holds a read of the
current test candidates, unless --reread says so.
"""

from __future__ import annotations

import time


def register(subparsers) -> None:
    # allow_abbrev=False: a prefix such as `--i` must not start a ledgered read of sealed labels.
    parser = subparsers.add_parser(
        "audit",
        allow_abbrev=False,
        help="data audit: labels, Exact share, missing fields, tokens, duplicates, query overlap",
    )
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="also read the sealed test labels once (ledger purpose stats:test-label-mix) for the "
        "test label mix and per-query Exact share",
    )
    parser.add_argument(
        "--reread",
        action="store_true",
        help="with --include-test: read again even though results/audit.json holds a read of the "
        "current test candidates (adds a ledger line)",
    )
    parser.set_defaults(func=_run)


def _run(args) -> int:
    from esci_search import audit

    started = time.perf_counter()
    reread = getattr(args, "reread", False)
    if reread and not args.include_test:
        print("audit: --reread only applies with --include-test")
        return 2
    read = args.include_test
    if read:
        from esci_search import sealing

        earlier = [e for e in sealing.ledger_entries() if e.get("purpose") == audit.TEST_PURPOSE]
        kept = audit.carried_test_section(audit.input_hashes(audit.TEST_INPUTS))
        if earlier and kept is not None and kept["status"] == "ok" and not reread:
            read = False
            print(
                f"audit: the ledger has {len(earlier)} read(s) with purpose {audit.TEST_PURPOSE} "
                f"and results/audit.json holds the read at {kept['read_utc']} of the current test "
                "candidates; not reading again (--reread reads again and adds a ledger line)"
            )
        else:
            print(
                f"audit: --include-test reads the sealed labels once; the ledger already has "
                f"{len(earlier)} read(s) with purpose {audit.TEST_PURPOSE}"
            )

    report = audit.run(include_test=read)
    if not read:
        kept = audit.carried_test_section(report["meta"]["inputs"])
        if kept is not None:
            report["test_labels"] = kept
            if kept["status"] == "ok":
                print(f"audit: kept the test section from the read at {kept['read_utc']}")
            else:
                print(f"audit: the saved test section is stale ({kept['reason']}); not shown")

    report["meta"]["runtime_s"] = round(time.perf_counter() - started, 1)
    report["meta"]["peak_memory_mb"] = audit.peak_memory_mb()
    for path in audit.write_outputs(report):
        print(f"audit: wrote {path}")
    _print_summary(report)
    return 0


def _print_summary(report: dict) -> None:
    """The key numbers, ASCII only (the Windows console is cp1252)."""
    from esci_search.audit import SHORT_NAMES

    lm = report["label_mix"]["train_dev"]["shares"]
    es = report["exact_share"]["train_dev"]
    rn = report["random_ndcg"]
    dup = report["duplicates"]
    pair = report["tokens"]["pairs"]["train_dev"]["title_brand_color"]
    tv = report["query_overlap"]["test_vs_train_dev"]
    conflicts = dup["conflicts"]["train_dev"]
    print(
        "label mix train+dev: "
        + " ".join(f"{k} {100 * v:.2f}%" for k, v in lm.items())
        + " (paper, all locales: E 43.72 S 34.33 C 5.13 I 16.82)"
    )
    print(
        f"exact share per query, train+dev: median {es['quantiles']['p50']:.3f}, "
        f"{es['queries_without_exact']} of {es['n_queries']} queries without an Exact"
    )
    if rn["status"] == "ok":
        print(
            f"random nDCG (closed form, {rn['gain_table']}): "
            f"dev {rn['dev']['mean']:.4f}, train {rn['train']['mean']:.4f}"
        )
    else:
        print(f"random nDCG: skipped ({rn['note']})")
    missing = report["missingness"]["all"]["fields"]
    print(
        "NaN share, all US products: "
        + ", ".join(f"{SHORT_NAMES[f]} {100 * v['nan_share']:.1f}%" for f, v in missing.items())
    )
    print(
        f"query + tbc text tokens, train+dev: p50 {pair['p50']:.0f} p90 {pair['p90']:.0f} "
        f"p99 {pair['p99']:.0f}; over 64: {100 * pair['over_max_len']['64']:.2f}%"
    )
    s = dup["summary"]
    print(
        f"duplicates: {s['nonsingleton_clusters']:,} clusters of 2+ holding "
        f"{s['products_in_nonsingleton_clusters']:,} products; conflicting labels in "
        f"{conflicts['queries_with_conflict']} train+dev queries"
    )
    triggers = "yes" if tv["novel_rule_triggers"] else "no"
    print(
        f"query overlap test vs train+dev: {tv['shared_queries']} of {tv['test_queries']} "
        f"({100 * tv['share']:.3f}%); novel-query rule triggers: {triggers}"
    )
    meta = report["meta"]
    memory = f", peak memory {meta['peak_memory_mb']:,.0f} MB" if meta.get("peak_memory_mb") else ""
    print(f"runtime {meta['runtime_s']:.1f} s{memory}")
