"""`esci anchor-read --purpose <declared exception> --systems <names> [--expect X --tol Y]`.

What it does: scores frozen anchor run files on the sealed test labels in one ledgered read.
Everything that can fail is checked before the labels are opened: the purpose must be a declared
exception that reproduces a published anchor from run files (sealing.DECLARED_EXCEPTIONS), each
system must be one that exception covers (no other system can ride on it), each run file must
match its sidecar's sha256 and cover exactly the judged test candidates, and a purpose already
read with the same files needs --reread. Then sealing.open_test_qrels(purpose, run_files=...)
logs one ledger line with every file's sha256 and returns the labels; every system is evaluated
under all four gain tables (full-list nDCG and nDCG@10), and only means over queries survive.
The aggregates and the gate verdict are merged into results/anchors.json under the same file
lock as `esci anchor` (commands/anchor.write_anchor). No per-query test number is printed or
written anywhere.

For anchor:readme-recipe-L4 it also reports each seed, the seed range, and the measured US
corrected-minus-swapped gap. That gap is reported, not gated: the README's 0.83 pools three
locales' predictions under swapped gains, so it is not a US target (docs/fragments/lab-l4.md).

Agent-written (2026-10-28). The orchestrator runs it; tests/test_reporting.py checks the sealing
path on a fake sealed table and a fake ledger.
"""

from __future__ import annotations

import json
import re

# Each run-file anchor and the only systems it may score. Closed-form random and the label mix
# are declared exceptions too, but they read no run file (`esci anchor random`, the audit).
ANCHOR_SYSTEMS = {
    "anchor:readme-recipe-L4": r"L4-readme-full-s\d+",
    "anchor:all-MiniLM-L12-v2-zero-shot": r"L2-minilm-l12-zs",
}
PUBLISHED = {
    "anchor:readme-recipe-L4": {
        "expect": 0.8562,
        "tol": 0.01,
        "source": "SQID (SIGIR eCom'24) Table 2: the README cross-encoder re-scored with corrected "
        "gains on the 8,956-query US Task-1 test, one unseeded run",
        "rule": "plan 2.8 week 3: the L4 seed range within +-0.01 of 0.8562",
    },
    "anchor:all-MiniLM-L12-v2-zero-shot": {
        "expect": 0.8292,
        "tol": 0.002,
        "source": "SQID (SIGIR eCom'24) Table 2: SBERT_text, all-MiniLM-L12-v2 zero-shot, query "
        "and title, US Task-1 test, corrected gains",
        "rule": "plan 2.8 week 2: 0.8292 reproduced within +-0.002",
    },
}
README_SWAPPED_NOTE = (
    "The README's 0.83 is not a US number: its pipeline pools us, es and jp predictions in one "
    "trec_eval call with swapped S/C gains. The gap here is the measured US swap effect, "
    "reported and not gated (dev: about 0.019; the plan's 0.026 = 0.8562 - 0.83 mixes the swap "
    "with the pooling)."
)


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "anchor-read",
        help="score frozen anchor run files on the sealed test labels (one ledgered "
        "declared-exception read; aggregates into results/anchors.json)",
    )
    parser.add_argument(
        "--purpose", required=True, help=f"one of: {', '.join(sorted(ANCHOR_SYSTEMS))}"
    )
    parser.add_argument("--systems", nargs="+", required=True, help="Protocol A test run names")
    parser.add_argument(
        "--expect", type=float, default=None,
        help="gate target for full-list nDCG (default: the purpose's published anchor)",
    )
    parser.add_argument(
        "--tol", type=float, default=None, help="gate tolerance (default: the published one)"
    )
    parser.add_argument(
        "--gate-table", default="linear_corrected", help="gain table the gate reads"
    )
    parser.add_argument(
        "--reread", action="store_true",
        help="allow a second read of files this purpose already read (logged again)",
    )
    parser.add_argument("--note", default="", help="extra text for the ledger line")
    parser.set_defaults(func=_anchor_read)


def check_request(purpose: str, systems: list[str]) -> None:
    """Refuse, before touching any data, a purpose that is not a run-file anchor, or a system
    that purpose does not cover."""
    from esci_search import sealing

    if purpose in sealing.FAMILIES:
        raise PermissionError(
            f"{purpose} is a pre-registered family read, not an anchor: it runs from the frozen "
            "prereg with a clean tree, never through anchor-read"
        )
    if purpose not in sealing.DECLARED_EXCEPTIONS:
        raise PermissionError(
            f"{purpose!r} is not a declared exception (sealing.DECLARED_EXCEPTIONS); develop on "
            "dev"
        )
    if purpose not in ANCHOR_SYSTEMS:
        raise PermissionError(
            f"{purpose} reads no run file; use its own command (esci anchor random, the audit)"
        )
    if not systems:
        raise PermissionError("no systems given")
    if len(set(systems)) != len(systems):
        raise PermissionError("a system is listed twice")
    pattern = re.compile(rf"^{ANCHOR_SYSTEMS[purpose]}$")
    others = [s for s in systems if not pattern.match(s)]
    if others:
        raise PermissionError(
            f"{', '.join(others)} not covered by {purpose} (allowed: {ANCHOR_SYSTEMS[purpose]}); "
            "a declared exception selects nothing only for the anchor it names"
        )


def load_anchor_runs(purpose: str, systems: list[str]) -> list[dict]:
    """Read and verify every run file without labels: sidecar present, sha256 equal to the
    sidecar's, declared exception (when the sidecar names one) equal to the purpose, and exact
    coverage of the judged test candidates."""
    from esci_search import reporting as rp
    from esci_search import runs

    judged = runs.candidates("test").select("query_id", "product_id")
    loaded = []
    for name in systems:
        path = runs.run_path("A", "test", name)
        side = path.with_suffix(".json")
        if not path.exists() or not side.exists():
            raise PermissionError(f"{name}: no Protocol A test run file and sidecar at {path}")
        sidecar = json.loads(side.read_text(encoding="utf-8"))
        frame, sha = rp.read_run_bytes(path)
        if sidecar.get("sha256") != sha:
            raise PermissionError(
                f"{name}: run file sha256 {sha[:12]} differs from its sidecar's "
                f"{str(sidecar.get('sha256'))[:12]}: the frozen file changed"
            )
        declared = sidecar.get("declared_exception")
        if declared is not None and declared != purpose:
            raise PermissionError(f"{name}: its sidecar declares {declared}, not {purpose}")
        run = frame.select("query_id", "product_id", "score")
        extra = run.join(judged, on=["query_id", "product_id"], how="anti").height
        absent = judged.join(run, on=["query_id", "product_id"], how="anti").height
        if extra or absent or run.height != judged.height:
            raise PermissionError(
                f"{name}: must score exactly the judged test candidates ({extra} unjudged rows, "
                f"{absent} missing)"
            )
        loaded.append({"name": name, "path": path, "sha256": sha, "sidecar": sidecar, "run": run})
    return loaded


def prior_reads(purpose: str, shas: set[str]) -> list[dict]:
    from esci_search import sealing

    return [
        e for e in sealing.ledger_entries()
        if e.get("purpose") == purpose and shas & set((e.get("run_files") or {}).values())
    ]


def anchor_key(purpose: str) -> str:
    """results/anchors.json key: "anchor:readme-recipe-L4" -> "readme_recipe_l4"."""
    return purpose.split(":", 1)[1].replace("-", "_").lower()


def summarize_read(purpose: str, results: dict, gate: dict | None, gate_table: str) -> dict:
    """Seed range and swap gap across the systems of one read (aggregates only)."""
    names = sorted(results)
    lc = {n: results[n]["ndcg"]["linear_corrected"] for n in names}
    out = {
        "systems": names,
        "ndcg_linear_corrected_range": [min(lc.values()), max(lc.values())],
        "ndcg_linear_corrected_spread": max(lc.values()) - min(lc.values()),
        "ndcg_linear_corrected_mean": sum(lc.values()) / len(lc),
    }
    gaps = {n: results[n].get("gap_linear") for n in names}
    if all(g is not None for g in gaps.values()):
        out["gap_linear"] = {
            "per_system": gaps,
            "mean": sum(gaps.values()) / len(gaps),
            "range": [min(gaps.values()), max(gaps.values())],
            "definition": "full-list nDCG under linear_corrected minus linear_swapped",
        }
    if purpose == "anchor:readme-recipe-L4":
        out["swapped_note"] = README_SWAPPED_NOTE
    if gate is not None:
        out["gate_table"] = gate_table
    return out


def _anchor_read(args) -> int:
    from esci_search import reporting as rp
    from esci_search import sealing
    from esci_search.commands.anchor import write_anchor

    purpose, systems = args.purpose, list(args.systems)
    try:
        check_request(purpose, systems)
        if args.gate_table not in rp.TABLES:
            raise PermissionError(f"unknown gain table {args.gate_table!r}")
        published = PUBLISHED.get(purpose, {})
        expect = args.expect if args.expect is not None else published.get("expect")
        tol = args.tol if args.tol is not None else published.get("tol")
        if (expect is None) != (tol is None):
            raise PermissionError("give both --expect and --tol, or neither")
        if tol is not None and not tol >= 0:
            raise PermissionError(f"--tol must be >= 0, got {tol}")
        loaded = load_anchor_runs(purpose, systems)
        prior = prior_reads(purpose, {item["sha256"] for item in loaded})
        if prior and not args.reread:
            when = ", ".join(sorted({str(e.get("utc")) for e in prior}))
            raise PermissionError(
                f"{purpose} already read these run files ({when}); pass --reread to read them "
                "again (logged as a new ledger line)"
            )
    except PermissionError as err:
        print(f"anchor-read: refused, nothing read: {err}")
        return 2

    gate_text = (
        f"; gate: full-list nDCG ({args.gate_table}) of every system within +-{tol} of {expect}"
        if expect is not None else "; no gate"
    )
    note = (
        f"esci anchor-read: full-list nDCG and nDCG@10 under four gain tables for "
        f"{', '.join(systems)}; aggregates only{gate_text}"
        + ("; re-read" if prior else "")
        + (f"; {args.note}" if args.note else "")
    )
    qrels = sealing.open_test_qrels(
        purpose, run_files=tuple(item["path"] for item in loaded), note=note
    )
    results = {}
    for item in loaded:
        frames = rp.evaluate_tables(item["run"], qrels)
        results[item["name"]] = rp.aggregate_tables(frames)
        del frames  # per-query test frames never leave this loop
    del qrels

    gate = None
    if expect is not None:
        gate = rp.anchor_gate(
            {n: r["ndcg"][args.gate_table] for n, r in results.items()}, expect, tol
        )
        gate["metric"] = f"ndcg ({args.gate_table})"
        gate["target_source"] = (
            "command line" if args.expect is not None and args.tol is not None
            else f"published default: {published.get('source')}"
        )
        if published.get("rule"):
            gate["rule"] = published["rule"]
    entry = {
        "split": "test",
        "purpose": purpose,
        "systems": {
            item["name"]: {
                "sha256": item["sha256"],
                "rung": item["sidecar"].get("rung"),
                "seed": item["sidecar"].get("seed"),
                **results[item["name"]],
            }
            for item in loaded
        },
        "summary": summarize_read(purpose, results, gate, args.gate_table),
        "gate": gate,
        "ledger_note": note,
        "computed_utc": rp.utc_now(),
        "git_head": rp.git_head(),
        "provenance": "agent-run: esci anchor-read (src/esci_search/commands/anchor_read.py)",
        "definition": "means over the 8,956 test queries of tie-aware full-list nDCG and nDCG@10 "
        "under the four gain tables (evaluator.evaluate_frame); no per-query number is kept",
    }
    path = write_anchor(anchor_key(purpose), "test", entry)

    print(f"anchor-read {purpose}: {len(results)} systems, test, aggregates only")
    print(f"  {'system':24} " + " ".join(f"{t:>17}" for t in rp.TABLES) + f" {'gap(lin)':>9}")
    for name, r in sorted(results.items()):
        print(f"  {name:24} " + " ".join(f"{r['ndcg'][t]:17.6f}" for t in rp.TABLES)
              + f" {r.get('gap_linear', float('nan')):+9.6f}")
        print(f"  {'  nDCG@10':24} " + " ".join(f"{r['ndcg@10'][t]:17.6f}" for t in rp.TABLES))
    summary = entry["summary"]
    lo, hi = summary["ndcg_linear_corrected_range"]
    print(f"  linear_corrected range {lo:.6f} to {hi:.6f} (spread {hi - lo:.6f})")
    if "gap_linear" in summary:
        g = summary["gap_linear"]
        print(f"  corrected-minus-swapped gap: mean {g['mean']:.6f}, range {g['range'][0]:.6f} "
              f"to {g['range'][1]:.6f}")
    if purpose == "anchor:readme-recipe-L4":
        print(f"  note: {README_SWAPPED_NOTE}")
    if gate is not None:
        print(f"  gate: {gate['verdict']} ({gate['reason']})")
    print(f"  wrote {path} [{anchor_key(purpose)}.test]")
    return 0
