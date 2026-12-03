"""`esci lexical ...`: Protocol B stage 1a, bm25s over the full US catalog (B-bm25 run files).

Agent-written (2026-10-28). The steps, in order (esci_search.retrieval_lexical has the details):
  postings  tokenize the cleaned catalog once, in worker processes; resumable per part
  tune      dev Protocol B for each (k1, b) of the fixed grid; resumable per pair
  build     save the selected configuration as a bm25s index (mmap-able) with a manifest
  retrieve  B-bm25 run files for train, dev and test; resumable per block of 1,000 queries
  report    the dev Protocol B table, with and without duplicate-cluster crediting
  latency   single-query top-500 latency on the loaded index, 1 and 2 threads
Steps that can run long take --max-minutes and print PARTIAL or DONE (docs/architecture.md):
repeat the same command until it prints DONE. No step reads test labels.
"""

from __future__ import annotations

import argparse
import json


def _splits(value: str) -> list[str]:
    from esci_search.runs import SPLITS

    splits = list(dict.fromkeys(s.strip() for s in value.split(",") if s.strip()))
    if not splits or any(s not in SPLITS for s in splits):
        raise argparse.ArgumentTypeError(f"expected a comma-separated subset of {','.join(SPLITS)}")
    return splits


def _threads_list(value: str) -> list[int]:
    try:
        out = [int(v) for v in value.split(",") if v.strip()]
    except ValueError as e:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from e
    if not out or any(t < 1 for t in out):
        raise argparse.ArgumentTypeError("thread counts must be positive")
    return out


def _budget_arg(parser) -> None:
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="stop cleanly after this many minutes and print PARTIAL; rerun to resume",
    )


def register(subparsers) -> None:
    from esci_search import retrieval_lexical as lex

    parser = subparsers.add_parser(
        "lexical", help="Protocol B stage 1a: bm25s top-500 over the US catalog (B-bm25)"
    )
    actions = parser.add_subparsers(dest="lexical_action", required=True)

    p = actions.add_parser("postings", help="tokenize the catalog into k1/b-independent postings")
    p.add_argument("--workers", type=int, default=6, help="tokenizer processes (1 = in-process)")
    p.add_argument("--force", action="store_true", help="rebuild even if current")
    _budget_arg(p)
    p.set_defaults(func=_postings)

    p = actions.add_parser(
        "tune", help=f"dev Protocol B over the k1/b grid ({len(lex.GRID)} pairs)"
    )
    p.add_argument("--threads", type=int, default=lex.DEFAULT_THREADS)
    _budget_arg(p)
    p.set_defaults(func=_tune)

    p = actions.add_parser("build", help="save the selected (or a given) k1/b as a bm25s index")
    p.add_argument("--k1", type=float, default=None)
    p.add_argument("--b", type=float, default=None)
    p.add_argument(
        "--parity-docs",
        type=int,
        default=20_000,
        help="documents in the bit-for-bit check against bm25s.BM25.index (0 skips it)",
    )
    p.set_defaults(func=_build)

    p = actions.add_parser("retrieve", help=f"write {lex.SYSTEM} run files from the built index")
    p.add_argument("--splits", type=_splits, default="train,dev,test")
    p.add_argument("--threads", type=int, default=lex.DEFAULT_THREADS)
    p.add_argument("--force", action="store_true", help="rewrite run files that are current")
    _budget_arg(p)
    p.set_defaults(func=_retrieve)

    p = actions.add_parser("report", help="dev Protocol B table from the B-bm25 dev run file")
    p.set_defaults(func=_report)

    p = actions.add_parser("latency", help="single-query top-500 latency (mmap, warm)")
    p.add_argument("--queries", type=int, default=500)
    p.add_argument("--threads", type=_threads_list, default="1,2")
    p.add_argument("--repeats", type=int, default=2, help="timed passes per setting")
    p.set_defaults(func=_latency)


def _postings(args) -> int:
    import time

    from esci_search import jobs
    from esci_search import retrieval_lexical as lex

    start = time.monotonic()
    done = lex.build_postings(
        workers=args.workers, budget=jobs.Budget(args.max_minutes), force=args.force
    )
    if done:
        manifest = json.loads((lex.postings_dir() / "manifest.json").read_text(encoding="utf-8"))
        print(json.dumps({k: manifest[k] for k in ("counts", "seconds", "memory")}, indent=2))
    return jobs.report(done, f"postings in {time.monotonic() - start:.0f}s")


def _tune(args) -> int:
    import time

    from esci_search import jobs
    from esci_search import retrieval_lexical as lex

    start = time.monotonic()
    done, record = lex.tune(threads=args.threads, budget=jobs.Budget(args.max_minutes))
    header = (
        "| k1 | b | E@100 | E@500 | ES@500 | DCG@10 low | DCG@10 up | judged@10 | E@500 plain | s |"
    )
    print(header)
    print("|" + "---|" * 10)
    for e in record["entries"]:
        c, p = e["clustered"], e["plain"]
        print(
            f"| {e['k1']:g} | {e['b']:g} | {c['pool_recall_e@100']:.4f} | "
            f"{c['pool_recall_e@500']:.4f} | {c['pool_recall_es@500']:.4f} | "
            f"{c['dcg@10_lower']:.4f} | {c['dcg@10_upper']:.4f} | {c['judged@10']:.4f} | "
            f"{p['pool_recall_e@500']:.4f} | {e['seconds']['total']} |"
        )
    if "selected" in record:
        print(f"selected: {record['selected']['config']} ({record['rule']})")
    return jobs.report(
        done, f"tune {len(record['entries'])}/{len(lex.GRID)} in {time.monotonic() - start:.0f}s"
    )


def _build(args) -> int:
    from esci_search import retrieval_lexical as lex

    if (args.k1 is None) != (args.b is None):
        print("give both --k1 and --b, or neither (the tuned selection)")
        return 2
    k1, b = (args.k1, args.b) if args.k1 is not None else lex.selected_config()
    path = lex.build_index(k1, b, parity_docs=args.parity_docs)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    print(f"[lexical] index {path}")
    print(
        json.dumps(
            {k: manifest[k] for k in ("index_id", "k1", "b", "bm25s_parity", "seconds", "memory")},
            indent=2,
        )
    )
    return 0


def _retrieve(args) -> int:
    import time

    from esci_search import jobs
    from esci_search import retrieval_lexical as lex

    start = time.monotonic()
    done = lex.write_runs(
        args.splits, threads=args.threads, budget=jobs.Budget(args.max_minutes), force=args.force
    )
    return jobs.report(
        done, f"{lex.SYSTEM} [{','.join(args.splits)}] in {time.monotonic() - start:.0f}s"
    )


def _report(args) -> int:
    from esci_search import retrieval_lexical as lex

    out = lex.dev_report()
    print(f"{lex.SYSTEM} dev, k1={out['k1']:g} b={out['b']:g}, {out['gains']}")
    print("| metric | per product | 95% CI | clusters credited once | 95% CI |")
    print("|---|---|---|---|---|")
    for metric in out["plain"]["table"]:
        a, c = out["plain"]["table"][metric], out["clustered"]["table"][metric]
        print(
            f"| {metric} | {a['mean']:.4f} | [{a['ci_low']:.4f}, {a['ci_high']:.4f}] | "
            f"{c['mean']:.4f} | [{c['ci_low']:.4f}, {c['ci_high']:.4f}] |"
        )
    for mode in ("plain", "clustered"):
        dist = out[mode]["share_of_judged_e_retrieved"]["@500"]
        bins = ", ".join(f"{k}: {v['queries']}" for k, v in dist["bins"].items())
        print(f"{mode}: share of judged E retrieved @500 over {dist['n']} queries: {bins}")
    print(f"[lexical] wrote {lex.report_path()}")
    return 0


def _latency(args) -> int:
    from esci_search import retrieval_lexical as lex

    out = lex.latency(n_queries=args.queries, threads=args.threads, repeats=args.repeats)
    print(f"{out['label']}; {out['queries']} dev queries, top {out['k']}, mmap, warm")
    for name, s in out["settings"].items():
        passes = "; ".join(f"p50 {p['p50_ms']:.2f} / p95 {p['p95_ms']:.2f}" for p in s["passes"])
        print(
            f"{name}: pooled p50 {s['pooled']['p50_ms']:.2f} ms, p95 {s['pooled']['p95_ms']:.2f} ms ({passes})"
        )
    t = out["tokenize_query"]
    print(f"query tokenization: p50 {t['p50_ms']:.3f} ms, p95 {t['p95_ms']:.3f} ms")
    print(f"[lexical] wrote {lex.latency_path()}")
    return 0
