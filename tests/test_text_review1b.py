"""Adversarial review of esci_search.text (rerun): numbers, docs, parsers and tokenizer robustness.

Agent-written (2026-10-28). A second "review 1" pass over text.py as it stands after the 14:31
revision. tests/test_text_review1.py belongs to the earlier reviewer and is left untouched. A
failing test exposes a defect (the assertion message carries the evidence); a passing test is a
brute-force or randomized confirmation of a claim. Nothing is xfail. The `data` tests read the
prepared ESCI files only: cleaned product text is rebuilt in memory and text.product_frame() is
patched, so no test touches the on-disk catalog cache. Test query text is read only for counts.

Updated by the fix pass (2026-10-28). Findings that were fixed now pin the fix. Tests that
compared a doc with a hard-coded number now read the number from the regenerated doc, so they
keep checking docs against code. Where a finding cannot be fixed by a lexical rule, the case is
a strict xfail whose reason carries the train/dev evidence. Each changed test says why.
"""

from __future__ import annotations

import argparse
import ast
import html
import inspect
import json
import os
import random
import re
import subprocess
import sys
import unicodedata

import pytest

from esci_search import config, text

FRAGMENT = config.REPO_ROOT / "docs" / "fragments" / "slices.md"
GUIDE = config.REPO_ROOT / "docs" / "study" / "text.md"
SLICES_JSON = config.results_dir() / "slices.json"

_PREPARED = config.prepared_dir()
_HAVE_DATA = all(
    (_PREPARED / name).exists()
    for name in ("us_train_dev.parquet", "us_test_candidates.parquet", "us_products.parquet")
)
needs_data = pytest.mark.skipif(not _HAVE_DATA, reason="needs `uv run esci data prepare`")


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def _clean_products(raw):
    """product_frame() columns for a slice of raw us_products rows, built in memory."""
    import polars as pl

    columns = {"product_id": raw["product_id"]}
    for name, column in text.PRODUCT_FIELDS.items():
        clean = text.clean_bullets if name == "bullets" else text.clean_field
        columns[name] = pl.Series(name, [clean(v) for v in raw[column].to_list()], dtype=pl.String)
    return pl.DataFrame(columns)


def _queries(split: str) -> list[str]:
    from esci_search import runs

    return runs.candidates(split).unique("query_id").sort("query_id")["query"].to_list()


# ------------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def dev_negation_catalog():
    """Cleaned fields of every product judged under a dev negation query (no cache access)."""
    pl = pytest.importorskip("polars")
    from esci_search import runs

    table = text.slice_table("dev").filter(pl.col("negation"))
    ids = runs.candidates("dev").join(table.select("query_id"), on="query_id")["product_id"]
    raw = (
        pl.scan_parquet(_PREPARED / "us_products.parquet")
        .select("product_id", *text.PRODUCT_FIELDS.values())
        .filter(pl.col("product_id").is_in(ids.unique().implode()))
        .collect()
    )
    return _clean_products(raw)


@pytest.fixture(scope="module")
def dev_metric(dev_negation_catalog):
    """negation_metric_report() for tbc and tbcb, with product_frame() served from memory."""
    with pytest.MonkeyPatch.context() as m:  # product_frame now takes columns= and build=
        m.setattr(text, "product_frame", lambda *args, **kwargs: dev_negation_catalog)
        return {t: text.negation_metric_report("dev", t) for t in ("tbc", "tbcb")}


@pytest.fixture(scope="module")
def dev_pairs(dev_negation_catalog):
    """Every judged pair of the dev negation slice with its tbc/tbcb text and violation flags."""
    pl = pytest.importorskip("polars")
    from esci_search import runs

    table = text.slice_table("dev").filter(pl.col("negation"))
    pairs = (
        runs.candidates("dev")
        .join(table.select("query_id", "checkable_terms", "negation_checkable"), on="query_id")
        .join(runs.labels("dev"), on=["query_id", "product_id"])
        .join(dev_negation_catalog, on="product_id", how="left")
    )
    terms = pairs["checkable_terms"].to_list()
    columns = {}
    for template in ("tbc", "tbcb"):
        docs = text.doc_texts(pairs.select(*text.TEMPLATES[template]), template).to_list()
        columns[f"doc_{template}"] = pl.Series(docs)
        columns[f"violated_{template}"] = pl.Series(
            [any(text.mentions_term(d, t) for t in ts) for d, ts in zip(docs, terms)]
        )
    return pairs.with_columns(**columns)


def _top1_rates(pairs, column: str, scored_only: bool) -> dict:
    """Brute-force top-1 violation rates: random, label-perfect best/worst/expected order."""
    import numpy as np
    import polars as pl

    rank = {"I": 0, "C": 1, "S": 2, "E": 3}
    per_query = pairs.group_by("query_id").agg(
        "esci_label", column, pl.col("negation_checkable").first()
    )
    rates: dict[str, list[float]] = {"random": [], "best": [], "worst": [], "expected": []}
    for labels, violated, checkable in per_query.select(
        "esci_label", column, "negation_checkable"
    ).iter_rows():
        if scored_only and not checkable:
            continue
        g = [rank[x] for x in labels]
        top = [v for r, v in zip(g, violated) if r == max(g)]
        rates["random"].append(float(np.mean(violated)))
        rates["best"].append(float(all(top)))
        rates["worst"].append(float(any(top)))
        rates["expected"].append(float(np.mean(top)))
    return {k: round(float(np.mean(v)), 4) for k, v in rates.items()}


# =============================================================== 1. numbers that do not reproduce


@pytest.mark.data
@needs_data
def test_committed_slices_json_matches_the_current_rules():
    # results/slices.json (13:29) predates the 14:31 revision of text.py. Recount every split by
    # brute force over the unique query texts (test: query text only, no labels).
    from esci_search import runs

    committed = json.loads(SLICES_JSON.read_text(encoding="utf-8"))
    diffs = {}
    for split in ("train", "dev", "test"):
        frame = runs.candidates(split).unique("query_id")
        flags = [text.query_slices(q) for q in frame["query"].to_list()]
        got = {s: sum(f[s] for f in flags) for s in text.SLICES}
        source_neg = [s == "negations" for s in frame["source"].to_list()]
        got["flagged_and_source_negations"] = sum(
            f["negation"] and s for f, s in zip(flags, source_neg)
        )
        entry = committed["splits"][split]
        want = {s: entry[s]["n"] for s in text.SLICES}
        want["flagged_and_source_negations"] = entry["negation_vs_esci_source"][
            "flagged_and_source_negations"
        ]
        bad = {k: (want[k], got[k]) for k in want if want[k] != got[k]}
        if bad:
            diffs[split] = bad
    assert not diffs, f"results/slices.json vs current rules, (committed, now): {diffs}"


@pytest.mark.data
@needs_data
def test_slice_tables_in_fragment_and_study_guide_match_the_current_rules():
    # Both docs print the same train/dev/test table; the README is meant to take the fragment.
    pl = pytest.importorskip("polars")
    now = {}
    for split in ("train", "dev", "test"):
        table = text.slice_table(split)
        now[split] = {s: int(table[s].sum()) for s in text.SLICES}
        if split == "dev":
            src = table["source"] == "negations"
            dev_source_flagged = int((table["negation"] & src).sum())
            cues = table.select(pl.col("negation_cues").explode()).drop_nulls()["negation_cues"]
            dev_cues = dict(cues.value_counts().iter_rows())
    row = re.compile(
        r"^\| (negation|number_unit|long|hard)\b[^|]*\| ([\d,]+) \([\d.]+%\) \| ([\d,]+) "
        r"\([\d.]+%\) \| ([\d,]+) \([\d.]+%\) \|$",
        re.MULTILINE,
    )
    diffs = []
    for path in (FRAGMENT, GUIDE):
        doc = path.read_text(encoding="utf-8")
        rows = row.findall(doc)
        assert len(rows) == 4, path.name
        for name, *counts in rows:
            for split, count in zip(("train", "dev", "test"), counts):
                if _int(count) != now[split][name]:
                    diffs.append((path.name, name, split, _int(count), now[split][name]))
    fragment = FRAGMENT.read_text(encoding="utf-8")
    m = re.search(r"flags (\d+) of the (\d+) dev queries in it", fragment)
    if _int(m.group(1)) != dev_source_flagged:
        diffs.append(
            ("slices.md", "dev negations-source flagged", _int(m.group(1)), dev_source_flagged)
        )
    m = re.search(r"Cue counts on dev, in queries: (.+?)\.", fragment)
    documented = {k: int(v) for k, v in re.findall(r"(\w+) (\d+)", m.group(1))}
    if documented != dev_cues:
        diffs.append(("slices.md", "dev cue counts", documented, dev_cues))
    assert not diffs, f"(doc, slice, split, documented, now): {diffs}"


@pytest.mark.data
@needs_data
def test_documented_negation_metric_reproduces(dev_metric, dev_pairs):
    # The fragment and study guide 5.5 quote the dev metric. Recomputed with the current code
    # (in-memory catalog, same doc_text and negation_metric_report), none of the counts or rates
    # match, and the documented rates are averaged over every negation query, including the ones
    # the docstring of negation_violated() says are "left out of the denominator".
    fragment = FRAGMENT.read_text(encoding="utf-8")
    pairs_q = re.search(r"On the ([\d,]+) judged dev pairs of the (\d+) negation queries", fragment)
    random_rate = re.search(r"A random top-1 violates on ([\d.]+)%", fragment)
    perfect = re.search(r"violates on ([\d.]+)% to ([\d.]+)% of them", fragment)
    violating = re.search(r"\| mentions a negated term \| ([\d,]+) \|", fragment)
    clean = re.search(r"\| does not \| ([\d,]+) \|", fragment)
    # The bullets share was hard-coded at 46.0; it is now read from the guide, which renders it
    # from results/slices.json, so the test keeps comparing the doc with the code.
    bullets_share = re.search(
        r"raises the flagged share to ([\d.]+)%", GUIDE.read_text(encoding="utf-8")
    )
    want = {
        "judged_pairs": _int(pairs_q.group(1)),
        "negation_queries": int(pairs_q.group(2)),
        "violating_pairs": _int(violating.group(1)),
        "clean_pairs": _int(clean.group(1)),
        "random_top1_pct": float(random_rate.group(1)),
        "label_perfect_best_pct": float(perfect.group(1)),
        "label_perfect_worst_pct": float(perfect.group(2)),
        "tbcb_flagged_share_pct": float(bullets_share.group(1)),
    }
    report = dev_metric["tbc"]
    rates = report["top1_violation_rate"]
    bullets = dev_metric["tbcb"]
    got = {
        "judged_pairs": report["judged_pairs"],
        "negation_queries": report["negation_queries"],
        "violating_pairs": report["violating_pairs"],
        "clean_pairs": report["label_mix"]["clean"]["n"],
        "random_top1_pct": round(100 * rates["random"], 1),
        "label_perfect_best_pct": round(100 * rates["label_perfect_best_order"], 1),
        "label_perfect_worst_pct": round(100 * rates["label_perfect_worst_order"], 1),
        "tbcb_flagged_share_pct": round(
            100 * bullets["violating_pairs"] / bullets["scored_pairs"], 1
        ),
    }
    diluted = _top1_rates(dev_pairs, "violated_tbc", scored_only=False)
    bad = {k: (want[k], got[k]) for k in want if want[k] != got[k]}
    assert not bad, (
        f"documented vs current (documented, now): {bad}; the same rates averaged over all "
        f"{dev_pairs['query_id'].n_unique()} negation queries instead of the scored ones: {diluted}"
    )


@pytest.mark.data
@needs_data
def test_negation_metric_report_matches_brute_force(dev_metric, dev_pairs):
    pl = pytest.importorskip("polars")
    report = dev_metric["tbc"]
    scored = dev_pairs.filter(pl.col("negation_checkable"))
    assert report["scored_pairs"] == scored.height
    assert report["violating_pairs"] == int(scored["violated_tbc"].sum())
    brute = _top1_rates(dev_pairs, "violated_tbc", scored_only=True)
    rates = report["top1_violation_rate"]
    assert rates == {
        "random": brute["random"],
        "label_perfect_expected": brute["expected"],
        "label_perfect_best_order": brute["best"],
        "label_perfect_worst_order": brute["worst"],
    }
    for name, flag in (("violating", True), ("clean", False)):
        labels = scored.filter(pl.col("violated_tbc") == flag)["esci_label"]
        mix = report["label_mix"][name]
        assert mix["n"] == labels.len()
        assert mix["shares"] == {k: round(float((labels == k).mean()), 4) for k in "ESCI"}


@pytest.mark.data
@needs_data
def test_negation_metric_report_uses_no_deprecated_polars_calls(dev_negation_catalog, monkeypatch):
    # text.py:1087 filters with `is_in(<Series>)`, which polars 2.1 flags as ambiguous and
    # deprecated ("use implode"). If a later polars reads the Series as one list element, the
    # scored set silently comes back empty. product_frame() at line 1074 already uses implode().
    import warnings

    monkeypatch.setattr(text, "product_frame", lambda *args, **kwargs: dev_negation_catalog)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")  # polars swallows an "error" filter raised from Rust
        text.negation_metric_report("dev")
    deprecated = [
        f"{w.filename.rsplit(os.sep, 1)[-1]}:{w.lineno}: {str(w.message).splitlines()[0]}"
        for w in caught
        if issubclass(w.category, DeprecationWarning)
    ]
    assert deprecated == []


@pytest.mark.data
@needs_data
def test_long_rule_table_in_study_guide_reproduces():
    # Study guide 5.7 (and the fragment: "From 6 words on, 71% of dev queries contain a function
    # word"): the lengths reproduce, the phrased() shares do not.
    np = pytest.importorskip("numpy")
    from esci_search import runs

    dev = runs.candidates("dev").unique("query_id")
    lengths = np.array([text.n_tokens(q) for q in dev["query"].to_list()])
    phrased = np.array([text.phrased(q) for q in dev["query"].to_list()])
    guide = GUIDE.read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d) \| ([\d,]+) \| ([\d.]+)% \| ([\d.]+)% \|$", guide, re.MULTILINE)
    assert [int(k) for k, *_ in rows] == [4, 5, 6, 7]
    want = {int(k): (_int(n), float(share)) for k, n, _, share in rows}
    got = {
        k: (int((lengths == k).sum()), round(100 * float(phrased[lengths == k].mean()), 1))
        for k in want
    }
    assert got == want, f"(queries, % phrased) per length, documented {want} vs now {got}"


PRECISION_JSON = config.results_dir() / "negation_precision.json"


@pytest.mark.data
@needs_data
def test_fragment_negation_sample_is_what_the_stated_draw_returns():
    # The judged table said it was slice_table("dev"), negation true, sample(n=30, seed=0,
    # shuffle=True). The dev negation slice lost a query in the revision, so the draw changed
    # and the 0.80 / 0.88 precision figures described a sample the code no longer produced.
    # Fixed: the judged samples are pinned by query id in results/negation_precision.json, and
    # the fragment states the fresh draw's procedure (population = the current dev negation
    # slice minus the recorded exclusions). Check that the stated draw returns the judged ids.
    pl = pytest.importorskip("polars")

    current = json.loads(PRECISION_JSON.read_text(encoding="utf-8"))["samples"]["current"]
    procedure = current["procedure"]
    flagged = text.slice_table("dev").filter(pl.col("negation"))["query_id"].to_list()
    excluded = {e["query_id"] for e in procedure["excluded"]}
    population = sorted(set(flagged) - excluded)
    drawn = (
        pl.DataFrame({"query_id": population})
        .sample(n=procedure["n"], seed=procedure["seed"], shuffle=True)["query_id"]
        .to_list()
    )
    documented = [i["query_id"] for i in current["items"]]
    assert drawn == documented, (
        f"{len(set(drawn) - set(documented))} of {procedure['n']} drawn queries are not judged "
        f"(dev negation slice now {len(flagged)})"
    )


def _judged_rows() -> list[tuple[str, str, str]]:
    """(query, terms, verdict) of the fragment's table of the fresh draw's errors."""
    return re.findall(
        r"^\| (.+?) \| (.*?) \| ((?:wrong|partial): .+?) \|$",
        FRAGMENT.read_text(encoding="utf-8"),
        re.MULTILINE,
    )


def test_judged_fragment_queries_keep_their_extracted_terms():
    # Confirmation: every judged string still parses to the terms that were judged, so the
    # verdicts still describe the parser. Now over both pinned samples, and the fragment's
    # table of errors and partials must be exactly the non-correct judged items.
    precision = json.loads(PRECISION_JSON.read_text(encoding="utf-8"))
    for sample in precision["samples"].values():
        items = sample["items"]
        assert [(i["query"], text.negated_terms(i["query"])) for i in items] == [
            (i["query"], i["terms"]) for i in items
        ]
    current = precision["samples"]["current"]["items"]
    assert _judged_rows() == [
        (i["query"], ", ".join(i["terms"]), f"{i['verdict']}: {i['note']}")
        for i in current
        if i["verdict"] != "correct"
    ]


# ================================================================ 2. docs that describe old code


def test_study_guide_edge_cases_for_doc_text_still_hold():
    # Study guide 3 ("An empty or missing field is skipped whole") and 7 (`doc_text({})` -> "")
    # and tests/test_text.py (two failing tests) described the pre-14:31 doc_text, which now
    # raises KeyError for a missing key. The code is right (review 1 asked for the scalar path
    # to fail like the bulk path), so the guide and test_text.py were fixed. This now reads the
    # guide's edge-case rows and checks each against the code.
    guide = GUIDE.read_text(encoding="utf-8")
    assert '| `doc_text({}, "tbcb")` | `KeyError` |' in guide
    with pytest.raises(KeyError):
        text.doc_text({}, "tbcb")
    row = re.search(r"^\| `doc_text\((\{.+?\}), \"tbcd\"\)` \| `(.+?)` \|", guide, re.MULTILINE)
    fields = ast.literal_eval(row.group(1))  # a dict literal written in our own guide
    assert set(fields) == set(text.TEMPLATES["tbcd"])
    assert text.doc_text(fields, "tbcd") == row.group(2) == "Mug. Color: Red."


@pytest.mark.data
@needs_data
def test_study_guide_title_facts_reproduce():
    # Study guide 4.2 quotes title counts; catalog_facts() applies the module's own rules
    # (_TITLE_FACTS, _ACCENTS) to the cleaned titles. Recomputed here on cleaned titles.
    pl = pytest.importorskip("polars")
    raw = pl.read_parquet(_PREPARED / "us_products.parquet", columns=["product_title"])
    titles = [text.clean_field(t) for t in raw["product_title"].to_list()]
    lowered = [t.lower() for t in titles]
    guide = GUIDE.read_text(encoding="utf-8")
    # The guide called the digit-then-letter count "glue a number to a unit". It now reports
    # both: the number glued to a unit spelling (_GLUED_UNIT) and the digit-then-letter count.
    claims = {
        "latin_diacritics": "carry diacritics",
        "inch_mark_after_number": "put an inch mark",
        "number_glued_to_unit": "glue a number to a unit",
        "digit_then_letter": "have a digit directly followed by a letter",
    }
    want = {
        key: _int(re.search(rf"([\d,]+) titles \([\d.]+%\) {phrase}", guide).group(1))
        for key, phrase in claims.items()
    }
    got = {
        "latin_diacritics": sum(
            1
            for t in titles
            if not t.isascii() and text._ACCENTS.search(unicodedata.normalize("NFKD", t))
        ),
        "inch_mark_after_number": sum(1 for t in lowered if text._INCH_MARK.search(t)),
        "number_glued_to_unit": sum(1 for t in lowered if text._GLUED_UNIT.search(t)),
        "digit_then_letter": sum(
            1 for t in lowered if text._TITLE_FACTS["digit_then_letter"][1].search(t)
        ),
    }
    assert got == want, f"documented {want} vs the module's rules now {got} (of {len(titles):,})"


@pytest.mark.data
@needs_data
def test_study_guide_brand_and_color_cleaning_counts():
    # Study guide 2.5 table said: brand has 0 rows with markup, color has 0 rows with entities
    # (the data has 1 and 48). The table is now rendered from results/text_catalog.json; this
    # reads every step cell of the brand and color rows and recounts it with the cleaner.
    pl = pytest.importorskip("polars")
    raw = pl.read_parquet(
        _PREPARED / "us_products.parquet", columns=["product_brand", "product_color"]
    )
    guide = GUIDE.read_text(encoding="utf-8")
    header = re.search(r"^\| Field \| Null \|.*\|$", guide, re.MULTILINE).group(0)
    columns = [c.strip().lower() for c in header.strip("|").split("|")]
    want, got = {}, {}
    for column, field in (("product_brand", "brand"), ("product_color", "color")):
        row = re.search(rf"^\| {field} \|.*\|$", guide, re.MULTILINE).group(0)
        cells = dict(zip(columns, (c.strip() for c in row.strip("|").split("|"))))
        counts = dict.fromkeys(text.STEPS, 0)
        for v in raw[column].drop_nulls().to_list():
            steps: set[str] = set()
            text._clean_text(v, steps)
            for s in steps:
                counts[s] += 1
        for step in text.STEPS:
            want[(field, step)] = _int(cells[step])
            got[(field, step)] = counts[step]
    assert got == want


def test_regeneration_commands_named_by_the_module_exist():
    # slices_report() and catalog_facts() write "regenerate with `uv run esci text ...`" into
    # their JSON, but no command module registers `text`.
    from esci_search import cli

    named = set(re.findall(r"uv run esci (\w+)", inspect.getsource(text)))
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    cli._register_command_modules(commands)
    assert named <= set(commands.choices) | {"data", "smoke"}, (named, sorted(commands.choices))


@pytest.mark.data
@pytest.mark.skipif(not text.products_clean_path().exists(), reason="no catalog cache on disk")
def test_catalog_cache_on_disk_matches_the_current_cleaning():
    # Read-only: the sidecar of the cache the builder listed. product_frame() would rebuild it
    # (about 35 s, 450 MB) on its next call, under every agent that reads the parquet directly.
    meta = json.loads(text.products_clean_path().with_suffix(".json").read_text(encoding="utf-8"))
    assert meta.get("cleaning_sha256") == text.cleaning_fingerprint(), {
        k: meta.get(k) for k in ("clean_version", "cleaning_sha256", "built_utc")
    }


# ========================================================== 3. document side of the violation metric


@pytest.mark.parametrize(
    "doc, term",
    [
        ("Bike Light. Batteries are not included.", "batteries"),
        ("Bike Light, Battery is not included", "batteries"),
        ("Bike Light - Batteries - Not Included", "batteries"),
        ("Bike Light, Batteries: Not Included", "batteries"),
        ("Table Lamp. Bulb is sold separately.", "bulb"),
        ("Hammock Chair (Stand is NOT Included)", "stand"),
        ("Paper Coffee Cups 12 oz. Lids are sold separately.", "lids"),
    ],
)
def test_doc_side_copula_forms_of_not_included_are_negations(doc, term):
    # mentions_term() documents "X not included" / "X sold separately" as negations, and catches
    # "Battery (Not Included)", but not the copula or punctuated forms bullets use.
    assert not text.mentions_term(doc, term)


_LINKS = {"is", "are", "was", "were", "-", ":", ",", "("}


def _with_copula_forms(original):
    def negated(toks):
        marked = original(toks)
        for i, tok in enumerate(toks):
            if not text._is_content(tok):
                continue
            j = i + 1
            while j < len(toks) and toks[j] in _LINKS:
                j += 1
            if toks[j : j + 2] == ["sold", "separately"] or (
                j + 1 < len(toks) and toks[j] == "not" and toks[j + 1] in text._POSTPOSED
            ):
                marked.add(i)
        return marked

    return negated


@pytest.mark.data
@needs_data
def test_dev_pairs_counted_as_violations_only_because_of_copula_forms(dev_pairs, monkeypatch):
    # Counterfactual on the judged dev pairs: accept "X is/are not included", "X - not
    # included", "X are sold separately". tbc text is unaffected; tbcb text (the bullets
    # ablation the docs quote) changes.
    flips = {}
    for template in ("tbc", "tbcb"):
        rows = dev_pairs.select(
            "query", f"doc_{template}", "checkable_terms", "esci_label", f"violated_{template}"
        ).rows()
        extended = _with_copula_forms(text._negated_positions)
        monkeypatch.setattr(text, "_negated_positions", extended)
        changed = [
            (label, query)
            for query, doc, terms, label, violated in rows
            if violated and not any(text.mentions_term(doc, t) for t in terms)
        ]
        monkeypatch.undo()
        flips[template] = changed
    assert flips == {"tbc": [], "tbcb": []}, {k: (len(v), v[:6]) for k, v in flips.items()}


def test_doc_side_with_or_without_is_not_an_exclusion():
    # The query side reads "with or without" as indifference; the document side masks the term.
    # Dev: "rc drone without camera" vs an Exact "Mini Remote Control Drone with/without Camera"
    # and "mug without handle" vs "Bushcraft with/without Handle" are both counted clean.
    assert text.negated_terms("gazebo with or without screen") == []
    got = {
        doc: text.mentions_term(doc, term)
        for doc, term in (
            ("Mini Remote Control Drone with/without Camera for Kids", "camera"),
            ("Gazebo with or without Netting", "netting"),
        )
    }
    assert all(got.values()), got


# =================================================================== 4. query-side negation parser


@pytest.mark.parametrize(
    "query", ["faucet cartridge w/ o-ring", "pump w/ O-Rings", "hose washer w/ o ring"]
)
def test_w_slash_space_o_ring_is_with_an_o_ring(query):
    # _W_OUT accepts "w/ o" + a word boundary, so "w/ o-ring" becomes "without -ring": a
    # negation of "ring" and the BM25 tokens "without ring".
    assert (text.negated_terms(query), "without" in text.tokenize(query)) == ([], False), (
        text.lexical_normalize(query)
    )


@pytest.mark.parametrize(
    "query",
    [
        "hate has no home here yard sign",  # dev
        "there is no planet b shirt",
        "i have no idea what im doing mug",
    ],
)
def test_no_after_an_auxiliary_is_a_sentence(query):
    # "not" after an auxiliary or pronoun is sentential (_sentential_not); "no" gets no such check,
    # and the merch rule only covers a leading "no".
    assert text.negated_terms(query) == []


@pytest.mark.parametrize(
    "query",
    ["george not found hoodie", "'love not perfect inspirational family' canvas"],  # dev, train
)
def test_slogans_on_unlisted_merchandise(query):
    assert text.negated_terms(query) == []


@pytest.mark.parametrize(
    "query, want",
    [
        ("02cool water bottle mist and sip without lid purple", ["lid"]),  # train
        ("siringes medical without needle large", ["needle"]),  # train
        ("coffee mug without lid black", ["lid"]),
    ],
)
def test_a_trailing_attribute_does_not_join_a_singular_negated_noun(query, want):
    # The two-word scope keeps "lid purple" as one term. mentions_term() needs a contiguous run,
    # so no product can ever violate the query: it is scored but silently unscorable.
    assert text.negated_terms(query) == want


@pytest.mark.data
@needs_data
def test_every_checkable_term_is_detected_in_a_plain_mention():
    # Confirmation: the query and document paths normalize a term identically.
    bad = []
    for split in ("train", "dev"):
        for q in _queries(split):
            for t in text.checkable_terms(q):
                if not text.mentions_term(f"Acme {t} kit", t):
                    bad.append((q, t))
    assert bad == []


# ============================================================================ 5. number/unit


_LEXICALLY_INSEPARABLE = pytest.mark.xfail(
    strict=True,
    reason="known limit, kept on train+dev evidence: 5 of the 7 queries that glue 'l' to a "
    "number are volumes or lengths ('110l laundry hamper', 'trash can kitchen 30l'), and 6 of "
    "the 7 'N pc' queries count pieces ('12 pc pot and pan set')",
)


@pytest.mark.parametrize(
    "query",
    [
        "hd fire 8 tablet",
        "902xl ink cartridges for hp printers",
        "pgi-280xl",
        pytest.param("husqvarna 322l", marks=_LEXICALLY_INSEPARABLE),
        pytest.param("saints row 3 pc", marks=_LEXICALLY_INSEPARABLE),
        "happy sweet 16 yard signs with stakes",
        "2a apparel",
    ],
)
def test_model_numbers_in_dev_queries_are_not_quantities(query):
    # All seven are dev queries the rule flagged. The fragment: "Bare model numbers ... do not
    # count". "tablets?" (pills) caught "fire 8 tablet"; glued xl/l/a caught ink and tool models.
    # Fixed: plural "tablets" only, one-digit xl sizes, no glued "a", no "yard sign". The two
    # left are strict xfails: dropping glued "l" or "pc" would lose more real quantities.
    assert not text.has_number_unit(query)


@pytest.mark.parametrize(
    "query",
    [
        "1 1/2 tablespoon",  # dev
        "1 tsp of grenetine without sweetener",  # train
        "1000 sq ft rug",
        "300 square feet carpet",
        "500 g coffee beans",
        "10 k gold ring",
        "100wh power bank",
    ],
)
def test_units_the_number_unit_rule_misses(query):
    assert text.has_number_unit(query)


@pytest.mark.parametrize(
    "query",
    [
        "diy crystal mold set with159 pcs kit",
        "fifth wheel to gooseneck adapter12\N{RIGHT DOUBLE QUOTATION MARK}",
    ],
)
def test_numbers_glued_after_a_letter_still_carry_their_unit(query):
    # Dev queries. lexical_normalize() splits "with159" into "with 159", but has_number_unit()
    # runs on clean_field() text, where the (?<![\w.]) guard rejects a number after a letter.
    assert text.has_number_unit(query), text.lexical_normalize(query)


# ========================================================================= 6. cleaning, tokens


def test_clean_field_reaches_a_fixpoint_past_the_pass_cap():
    # _MAX_PASSES = 12; each pass peels one "&amp;" level, so 13 levels leave one behind and
    # clean_field() is not idempotent.
    raw = "Black &" + "amp;" * 13 + " Decker"
    once = text.clean_field(raw)
    assert (once, text.clean_field(once)) == ("Black & Decker", "Black & Decker")


def test_clean_field_treats_a_numpy_nan_as_missing():
    # The docstring promises NaN -> "". np.float32 is not a float subclass, so str() gives "nan",
    # which doc_text() would then print as "Brand: nan.".
    np = pytest.importorskip("numpy")
    assert (text.clean_field(np.float32("nan")), text.clean_field(np.float64("nan"))) == ("", "")


def test_c1_control_characters_do_not_survive_cleaning():
    # cp1252 bytes decoded as Latin-1 (mojibake): 110 US titles keep \x92/\x96/\x94/... after
    # cleaning; _INVISIBLE drops C0 controls only. The tokenizer then splits "men", "s".
    out = text.clean_field("Men\x92s Running Shoes \x96 Size 10")
    assert not any("\x80" <= c <= "\x9f" for c in out), repr(out)


def test_bidi_marks_do_not_split_words():
    # U+200E/U+200F survive cleaning (19 titles, 65 colors, 2 brands keep U+200E) and, being
    # non-word characters, cut a word in two for the tokenizer and the negation parser.
    lrm, rlm = "\N{LEFT-TO-RIGHT MARK}", "\N{RIGHT-TO-LEFT MARK}"
    got = [text.tokenize(f"Sam{lrm}sung Galaxy"), text.tokenize(f"Black{rlm}Out Curtains")]
    assert got == [["samsung", "galaxi"], ["blackout", "curtain"]], got


def test_tokenize_agrees_with_the_query_rules_on_escaped_queries():
    # Every query helper cleans its input (_parse_tokens, has_number_unit, n_tokens); tokenize()
    # does not. "&#34;bed swing without stand&#34;" is a real train+dev query.
    raw, plain = "&#34;bed swing without stand&#34;", '"bed swing without stand"'
    assert text.query_slices(raw) == text.query_slices(plain)
    assert text.tokenize(raw) == text.tokenize(plain)


_WORDS = [
    "in", "w/o", "w/", "5", "10", "lbs", "oz", "x", '"', "'", "men's", "2-in-1", "ft", "no",
    "not", "the", "with", "without", "12oz", "\N{RIGHT SINGLE QUOTATION MARK}",
    "\N{RIGHT DOUBLE QUOTATION MARK}", "Pok\N{LATIN SMALL LETTER E WITH ACUTE}mon",
]  # fmt: skip


@pytest.mark.parametrize("seed", [1, 2])
def test_tokenize_agrees_with_bm25s_on_random_wide_unicode(seed):
    bm25s = pytest.importorskip("bm25s")
    stemmer = pytest.importorskip("Stemmer")
    rng = random.Random(seed)
    pool = [chr(c) for c in range(0x20, 0x250)]
    wide = (rng.randrange(0x250, 0x30000) for _ in range(2000))
    pool += [chr(c) for c in wide if not 0xD800 <= c <= 0xDFFF]

    def word() -> str:
        if rng.random() < 0.5:
            return rng.choice(_WORDS)
        return "".join(rng.choice(pool) for _ in range(rng.randint(1, 6)))

    texts = [
        rng.choice([" ", "", "-", "/"]).join(word() for _ in range(rng.randint(0, 12)))
        for _ in range(4000)
    ]
    ours = text.tokenize_many(texts)
    assert ours == [text.tokenize(t) for t in texts]
    theirs = bm25s.tokenize(  # tokenize() cleans its input now: the identity uses clean_field
        [text.lexical_normalize(text.clean_field(t)) for t in texts],
        token_pattern=text.TOKEN_PATTERN,
        stopwords="en",
        stemmer=stemmer.Stemmer("english"),
        return_ids=False,
        show_progress=False,
    )
    assert ours == theirs


# =============================================================== 7. templates: scalar vs bulk


_POOL = [
    "", None, " ", "Mug", "Acme Inc.", "Wow!", "Size:", "Blue,", "Ends?", "semi;", ".", "...",
    "Pok\N{LATIN SMALL LETTER E WITH ACUTE}mon", "end.\N{COMBINING ACUTE ACCENT}", "x" * 200,
    "Brand:", "Color: Red", "\N{IDEOGRAPHIC FULL STOP}", "\N{HORIZONTAL ELLIPSIS}", "a\nb",
    "\N{ZERO WIDTH SPACE}", "emoji \N{GRINNING FACE}", "(paren)", "!?",
]  # fmt: skip


@pytest.mark.parametrize("seed", [3, 4])
def test_doc_text_scalar_equals_bulk_with_and_without_labels(seed):
    pl = pytest.importorskip("polars")
    rng = random.Random(seed)
    rows = [{c: rng.choice(_POOL) for c in text.PRODUCT_FIELDS} for _ in range(3000)]
    frame = pl.DataFrame(rows, schema={c: pl.String for c in text.PRODUCT_FIELDS})
    for template in text.TEMPLATES:
        for labels in (True, False):
            bulk = text.doc_texts(frame, template, labels).to_list()
            assert bulk == [text.doc_text(r, template, labels) for r in rows], (template, labels)


@pytest.mark.data
@needs_data
def test_doc_text_scalar_equals_bulk_on_real_catalog_rows():
    pl = pytest.importorskip("polars")
    raw = pl.read_parquet(
        _PREPARED / "us_products.parquet", columns=["product_id", *text.PRODUCT_FIELDS.values()]
    ).gather_every(40)
    frame = _clean_products(raw)
    rows = frame.to_dicts()
    for template in text.TEMPLATES:
        for labels in (True, False):
            bulk = text.doc_texts(frame, template, labels).to_list()
            assert bulk == [text.doc_text(r, template, labels) for r in rows], (template, labels)


def test_text_outputs_do_not_depend_on_the_hash_seed():
    # Word lists are frozensets; nothing that reaches an output may iterate one.
    code = (
        "import hashlib, json; from esci_search import text\n"
        "qs = ['energy bar without nuts or seeds', 'gluten, dairy & soy free crackers',"
        " 'no box spring needed full bed', '10 ft x 30 in liner w/o pump', 'non-gmo snacks']\n"
        "out = [text.cleaning_fingerprint(),"
        " [[n.cue, list(n.terms)] for q in qs for n in text.negations(q)],"
        " [text.tokenize(q) for q in qs], [text.query_slices(q) for q in qs],"
        " text.doc_text({'title': 'Mug', 'brand': 'Acme', 'color': None})]\n"
        "print(hashlib.sha256(json.dumps(out).encode()).hexdigest())\n"
    )
    digests = set()
    for seed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(config.REPO_ROOT / "src")}
        done = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        digests.add(done.stdout.strip())
    assert len(digests) == 1


# ====================================================================== 8. slices: confirmations


@pytest.mark.data
@needs_data
def test_slice_table_equals_brute_force_and_hard_is_the_union():
    from esci_search import runs

    for split in ("train", "dev", "test"):
        table = text.slice_table(split)
        frame = runs.candidates(split).unique("query_id").sort("query_id")
        assert table["query_id"].to_list() == frame["query_id"].to_list()
        flags = [text.query_slices(q) for q in frame["query"].to_list()]
        for s in text.SLICES:
            assert table[s].to_list() == [f[s] for f in flags], (split, s)
        assert (table["hard"] == (table["negation"] | table["number_unit"] | table["long"])).all()


@pytest.mark.data
@needs_data
def test_long_threshold_rederives_from_dev():
    np = pytest.importorskip("numpy")
    lengths = text.slice_table("dev")["n_tokens"].to_numpy()
    q = float(np.quantile(lengths, text.LONG_QUANTILE))
    assert (q, int(np.ceil(q)), int((lengths >= text.LONG_MIN_TOKENS).sum())) == (6.0, 6, 577)


def _fullwidth(s: str) -> str:
    return "".join(
        chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else ("\N{IDEOGRAPHIC SPACE}" if c == " " else c)
        for c in s
    )


@pytest.mark.data
@needs_data
def test_query_rules_are_invariant_to_surface_forms_of_real_queries():
    rng = random.Random(0)
    queries = rng.sample(_queries("train") + _queries("dev"), 4000)
    transforms = {
        "upper": str.upper,
        "html_escape": html.escape,
        "fullwidth": _fullwidth,
        "nfd": lambda s: unicodedata.normalize("NFD", s),
        "spaces": lambda s: "  " + s.replace(" ", " \t ") + " ",
        "nbsp": lambda s: s.replace(" ", "\N{NO-BREAK SPACE}"),
        "curly_apostrophe": lambda s: s.replace("'", "\N{RIGHT SINGLE QUOTATION MARK}"),
    }
    bad = []
    for q in queries:
        want = (text.query_slices(q), text.negated_terms(q), text.checkable_terms(q))
        for name, f in transforms.items():
            t = f(q)
            if (text.query_slices(t), text.negated_terms(t), text.checkable_terms(t)) != want:
                bad.append((name, q))
    assert bad == []


@pytest.mark.data
@needs_data
def test_negation_metric_refuses_test_labels_without_touching_the_seal(monkeypatch):
    from esci_search import sealing

    def opened(*args, **kwargs):
        raise AssertionError("sealing.open_test_qrels was called")

    monkeypatch.setattr(sealing, "open_test_qrels", opened)
    monkeypatch.setattr(text, "product_frame", lambda *args, **kwargs: opened())
    with pytest.raises(PermissionError):
        text.negation_metric_report("test")
    # The label-free rate on test is gated by the ledger too (fixed in this pass).
    with pytest.raises(PermissionError):
        text.negation_violations(None, "test")
