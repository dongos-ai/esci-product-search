"""Adversarial review of esci_search.text: cleaning, templates, lexical tokens and query rules.

Agent-written (2026-10-28). Review 1 of the text module. A failing test here exposes a defect
found in review (the assertion message carries the evidence); a passing test is a brute-force or
randomized confirmation of a claim the module or its study guide makes. Nothing is xfail. The
`data` tests need the prepared ESCI files and a fresh cleaned catalog cache (`uv run esci text
cache`), and skip without them. Test query text is read only to count slices
(us_test_candidates.parquet holds no labels).

Updated by the fix pass after review 2 (2026-10-28): tests whose findings were fixed now pin the
fix, tests that compared docs with hard-coded numbers now compare the generated docs and the
committed results with a brute-force recomputation, and the cross-check of the audit's
pair-length table moved to the audit's own review (tests/test_audit_review1.py). Each changed
test says what changed and why.
"""

from __future__ import annotations

import html
import json
import random
import re

import pytest

from esci_search import config, text

# ---------------------------------------------------------------------------------- helpers


def _runs(query: str, term: str) -> int:
    """How many times a term's stems occur as a contiguous run in the query's parse tokens."""
    wanted = [text.stem(w) for w in text._TOKEN.findall(text.lexical_normalize(term))]
    words = [text.stem(t) for t in text._parse_tokens(query) if t[:1].isalnum()]
    k = len(wanted)
    return sum(words[p : p + k] == wanted for p in range(len(words) - k + 1))


def _random_query(rng: random.Random) -> str:
    vocab = sorted(
        text._words(
            """without w/o no not non except excluding minus sans free of from for the a any my you
            nuts lid handle wheels sugar gluten soy camera freezer hood cord light box zinc pump
            strap screen bell glass shirt sign mug book men kids queen pack set size inch 2 10
            32oz 4k and or & / , . ( ) - is are that included needed added required vitamin d
            energy bar office chair bread drone fridge jacket lamp watch frame gloves latex powder"""
        )
    )
    return " ".join(rng.choice(vocab) for _ in range(rng.randint(1, 9)))


# ---------------------------------------------------------------------------------- cleaning


def test_clean_field_reaches_a_fixpoint_with_invisible_characters_inside_markup():
    # Invisible characters are deleted after the unescape/strip/NFKC loop, so deleting them can
    # create a tag or an entity that the loop never sees. One cleaning pass then leaves markup
    # in the cached catalog, and clean_field is not idempotent.
    zwsp, shy, wj = "\N{ZERO WIDTH SPACE}", "\N{SOFT HYPHEN}", "\N{WORD JOINER}"
    cases = [f"<{zwsp}b>Bold</{zwsp}b> mug", f"Tom &{shy}amp; Jerry", f"Red<{wj}br>Blue"]
    report = {
        raw: (text.clean_field(raw), text.clean_field(text.clean_field(raw))) for raw in cases
    }
    bad = {raw: pair for raw, pair in report.items() if pair[0] != pair[1]}
    assert not bad, f"clean_field is not idempotent (raw -> once, twice): {bad}"


def test_clean_field_keeps_ampersand_words_that_start_like_legacy_entities():
    # html.unescape decodes HTML5 legacy entities that have no semicolon ("&LT", "&not", "&deg")
    # even when a letter follows. In plain-text fields "&" is literal. Catalog evidence (raw
    # us_products.parquet): a bullet "Compatible with Verizon 5G&LTE" becomes "5G<E", and
    # "&degree;" becomes "°ree;" (80 rows across fields).
    cases = {
        "Compatible with Verizon 5G&LTE, T-Mobile": "Compatible with Verizon 5G&LTE, T-Mobile",
        "Gaming PC&GTX 1660 Bundle": "Gaming PC&GTX 1660 Bundle",
        "rock&notes guitar picks": "rock&notes guitar picks",
    }
    got = {raw: text.clean_field(raw) for raw in cases}
    assert got == cases


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_clean_field_and_bullets_are_idempotent_on_random_markup(seed):
    rng = random.Random(seed)
    pieces = [
        "<b>", "</b>", "<br>", "<BR/>", "< br >", '<p style="x">', "</p>", "<li>", "</li>",
        "&amp;", "&lt;", "&gt;", "&quot;", "&#39;", "&nbsp;", "&amp;amp;", "\N{FULLWIDTH LESS-THAN SIGN}br\N{FULLWIDTH GREATER-THAN SIGN}",
        "\N{FULLWIDTH LATIN SMALL LETTER W}", "\N{TRADE MARK SIGN}", "\N{VULGAR FRACTION ONE HALF}",
        "<Revival Ver.>", "a < b", " ", "\n", "\t", "Size", "10", "inch", "caf\N{LATIN SMALL LETTER E WITH ACUTE}",
        ".", "!", ":", ",",
    ]  # fmt: skip
    for _ in range(3000):
        raw = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 14)))
        once = text.clean_field(raw)
        assert text.clean_field(once) == once, repr(raw)
        bullets = text.clean_bullets(raw)
        assert text.clean_bullets(bullets) == bullets, repr(raw)


# --------------------------------------------------------------------------------- templates


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_doc_text_scalar_equals_bulk_on_random_rows(seed):
    pl = pytest.importorskip("polars")
    rng = random.Random(seed)
    pool = [
        "", None, " ", "Mug", "Acme Inc.", "Wow!", "Size:", "Blue,", "Ends?", "semi;", "x" * 300,
        "Pok\N{LATIN SMALL LETTER E WITH ACUTE}mon", "caf\N{LATIN SMALL LETTER E WITH ACUTE} \N{VULGAR FRACTION ONE HALF}",
        "dots...", 'quote"', "(paren)", "Tab\there", "Line\nbreak", "\N{ZERO WIDTH SPACE}",
        "emoji \N{GRINNING FACE}", "e\N{COMBINING ACUTE ACCENT}", "end.\N{COMBINING ACUTE ACCENT}",
    ]  # fmt: skip
    rows = [{c: rng.choice(pool) for c in text.PRODUCT_FIELDS} for _ in range(2000)]
    frame = pl.DataFrame(rows, schema={c: pl.String for c in text.PRODUCT_FIELDS})
    for template in text.TEMPLATES:
        assert text.doc_texts(frame, template).to_list() == [
            text.doc_text(r, template) for r in rows
        ]


def test_doc_text_scalar_and_bulk_agree_when_a_template_column_is_absent():
    # The docstrings promise byte-for-byte agreement. For a frame without the bullets column the
    # scalar path used to treat bullets as empty while the bulk path raised
    # ColumnNotFoundError: a serving dict keyed "product_brand" silently dropped the brand.
    # Fixed by making the scalar path raise too, so this pins that both fail loudly. (The
    # original assertion computed the scalar result outside the try, so it errored once fixed.)
    pl = pytest.importorskip("polars")
    rows = [{"title": "Mug", "brand": "Acme", "color": "Red"}]
    frame = pl.DataFrame(rows)
    with pytest.raises(KeyError):
        text.doc_text(rows[0], "tbcb")
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        text.doc_texts(frame, "tbcb")


def _fake_source(root, title: str):
    pl = pytest.importorskip("polars")
    path = root / "prepared" / "us_products.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "product_id": ["B0001", "B0002"],
            "product_title": [title, "Cup"],
            "product_brand": ["Acme", None],
            "product_color": ["Red", None],
            "product_bullet_point": ["One\nTwo", None],
            "product_description": [None, "<p>x</p>"],
        }
    ).write_parquet(path, compression="uncompressed", statistics=False)
    return path


def test_product_frame_rebuilds_when_the_source_changes_at_the_same_size(tmp_path, monkeypatch):
    # The cache key was (CLEAN_VERSION, source byte size). A re-prepared source with different
    # content but the same size was served from the stale cache. (product_frame now builds
    # only when asked, so the calls pass build=True.)
    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    source = _fake_source(tmp_path, "Mug A")
    assert text.product_frame(build=True)["title"].to_list() == ["Mug A", "Cup"]
    size = source.stat().st_size
    _fake_source(tmp_path, "Mug B")
    assert source.stat().st_size == size  # same size, different content
    assert not text.catalog_cache_status()["fresh"]
    assert text.product_frame(build=True)["title"].to_list() == ["Mug B", "Cup"]


def test_product_frame_rebuilds_after_a_corrupt_sidecar(tmp_path, monkeypatch):
    # The sidecar was written after the parquet, without a .part rename. A run killed in between
    # left a truncated JSON, and every later call raised instead of rebuilding.
    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    _fake_source(tmp_path, "Mug A")
    text.product_frame(build=True)
    text.products_clean_path().with_suffix(".json").write_text("{", encoding="utf-8")
    try:
        titles = text.product_frame(build=True)["title"].to_list()
    except ValueError as e:  # json.JSONDecodeError
        titles = f"raised {type(e).__name__}"
    assert titles == ["Mug A", "Cup"]


# ---------------------------------------------------------------------------- lexical tokens


def test_lexical_normalize_is_lowercase_for_every_code_point():
    # bm25s.tokenize lowercases again after lexical_normalize; agreement needs that to be a no-op.
    bad = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        out = text.lexical_normalize("a" + chr(cp) + "b 1" + chr(cp))
        if out.lower() != out:
            bad.append(hex(cp))
    assert bad == []


_CHARS = (
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789      .,;:!?'\"-/&()#$%*+"
    "\N{LATIN SMALL LETTER E WITH ACUTE}\N{LATIN CAPITAL LETTER A WITH GRAVE}\N{LATIN SMALL LETTER N WITH TILDE}"
    "\N{LATIN SMALL LETTER SHARP S}\N{LATIN CAPITAL LETTER SHARP S}\N{LATIN CAPITAL LETTER I WITH DOT ABOVE}"
    "\N{LATIN CAPITAL LETTER D WITH SMALL LETTER Z WITH CARON}\N{GREEK CAPITAL LETTER SIGMA}"
    "\N{GREEK SMALL LETTER FINAL SIGMA}\N{CYRILLIC CAPITAL LETTER SHORT I}\N{CJK UNIFIED IDEOGRAPH-4E2D}"
    "\N{HIRAGANA LETTER GA}\N{FULLWIDTH LATIN CAPITAL LETTER U}\N{FULLWIDTH DIGIT TWO}\N{KELVIN SIGN}"
    "\N{ROMAN NUMERAL TWELVE}\N{LATIN SMALL LIGATURE FI}\N{SUPERSCRIPT TWO}\N{VULGAR FRACTION ONE HALF}"
    "\N{RIGHT SINGLE QUOTATION MARK}\N{LEFT SINGLE QUOTATION MARK}\N{RIGHT DOUBLE QUOTATION MARK}"
    "\N{PRIME}\N{DOUBLE PRIME}\N{COMBINING ACUTE ACCENT}\N{COMBINING DIAERESIS}\N{ZERO WIDTH SPACE}"
    "\N{NO-BREAK SPACE}\N{EN DASH}\N{TRADE MARK SIGN}\N{DEGREE SIGN}\N{MULTIPLICATION SIGN}"
)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tokenize_agrees_with_bm25s_and_bulk_on_random_text(seed):
    bm25s = pytest.importorskip("bm25s")
    stemmer_module = pytest.importorskip("Stemmer")
    rng = random.Random(seed)
    texts = ["".join(rng.choice(_CHARS) for _ in range(rng.randint(0, 40))) for _ in range(2000)]
    texts += ["5 lbs w/o lid", "2 in 1", "10in", "W/OUT", "men's 32oz", "", None]
    ours = text.tokenize_many(texts)
    assert ours == [text.tokenize(t) for t in texts]
    # tokenize() now cleans its input (review 2), so the identity is stated on cleaned text.
    theirs = bm25s.tokenize(
        [text.lexical_normalize(text.clean_field(t)) for t in texts],
        token_pattern=text.TOKEN_PATTERN,
        stopwords="en",
        stemmer=stemmer_module.Stemmer("english"),
        return_ids=False,
        show_progress=False,
    )
    assert ours == theirs


def test_feet_and_inches_keep_both_numbers():
    # The foot rule refuses a mark followed by a digit, then the apostrophe rule deletes it, so
    # 5 ft 5 in becomes the number 55. 1,153 catalog titles hold a feet-inches length, e.g.
    # "Poly Tarp (Finished Size Approx. 9'6\" x 17'6\")" -> "96 inch x 176 inch".
    got = {s: text.tokenize(s) for s in ["5'5\" wig", "Tarp 9'6\" x 17'6\""]}
    assert got == {
        "5'5\" wig": ["5", "ft", "5", "inch", "wig"],
        "Tarp 9'6\" x 17'6\"": ["tarp", "9", "ft", "6", "inch", "x", "17", "ft", "6", "inch"],
    }


def test_double_right_quote_after_a_number_is_inches():
    # Two right single quotes are a common inch mark ("10.4’’ display", 534 catalog titles). The
    # inch rule lists '' and ′′ but not ’’, so the foot rule reads the first one: 16 feet.
    rsq = "\N{RIGHT SINGLE QUOTATION MARK}"
    tokens = text.tokenize(f"Kids Bike Tire for 16{rsq}{rsq} Bikes")
    assert "inch" in tokens and "ft" not in tokens, tokens


def test_glued_foot_dimensions_tokenize_like_spaced_ones():
    # "10'x10'" loses its first foot mark ("10 x 10 ft"), "10' x 10'" keeps both. 734 catalog
    # titles glue a foot mark to "x" (gazebos, tarps, rugs).
    assert text.tokenize("10'x10' gazebo") == text.tokenize("10' x 10' gazebo")


def test_in_before_a_number_word_is_not_inches():
    # The unit rule keeps "2 in 1" but maps "3 in one" to "3 inch one" (25 catalog titles such as
    # "3-IN-ONE oil" spelled "3 in One"; train query "baby 3 in one car seat"). has_number_unit
    # has the same hole: it excludes "4 in 1" but flags "3 in one".
    assert "inch" not in text.tokenize("3 in one oil")
    assert not text.has_number_unit("baby 3 in one car seat")


# --------------------------------------------------------------------------------- negation


def test_except_for_terms_stay_checkable():
    # The parser supports "except for X" (it skips "for"), but the document-side check treats
    # "for" as a clause break, so the query's own negated X counts as a mention outside the
    # negation. checkable_terms() then drops X and negation_violated() can never fire.
    query = "toy bundle except for dolls"
    assert text.negated_terms(query) == ["dolls"]
    assert text.checkable_terms(query) == ["dolls"]
    assert text.negation_violated(query, "Barbie Dolls Toy Bundle")


@pytest.mark.parametrize("seed", [0, 1])
def test_a_term_mentioned_only_inside_its_negation_stays_checkable(seed):
    # Every other cue form: the document-side rules recognize the query-side negation.
    rng = random.Random(seed)
    nouns = sorted(
        text._words(
            "nuts lid handle wheels sugar gluten soy camera freezer hood cord zinc pump bell"
        )
    )
    products = ["energy bar", "mug", "office chair", "bread", "drone", "mini fridge", "lamp"]
    tails = ["for kids", "black", "2 pack", "large", "cheap", "with handle", "queen", ""]
    forms = [
        "without {n}", "without the {n}", "w/o {n}", "no {n}", "not {n}", "non {n}",
        "except {n}", "excluding {n}", "minus {n}", "sans {n}", "free of {n}", "free from {n}",
        "{n} free", "{n}-free", "{n} not included", "no {n} needed", "without {n} or {m}",
        "{n} and {m} free", "without any {n}", "(no {n})", "- no {n}", "without {n}, {m}",
    ]  # fmt: skip
    bad = []
    for _ in range(4000):
        n, m = rng.sample(nouns, 2)
        parts = [rng.choice(products), rng.choice(forms).format(n=n, m=m), rng.choice(tails)]
        query = " ".join(p for p in parts if p)
        for term in text.negated_terms(query):
            if _runs(query, term) == 1 and term not in text.checkable_terms(query):
                bad.append((query, term))
    assert bad == []


def test_merch_queries_with_postposed_not_are_slogans():
    # The study guide (5.3) and the fragment: a "not" in a query naming a shirt, sign, sticker
    # etc. is a slogan, unless the merch word is the negated one. The postposed branch
    # ("X not included/required/allowed") returns before the merch check. "mask not required
    # sign" is a dev query (flagged, term "mask").
    queries = ["mask not required sign", "dogs not allowed sign", "batteries not included shirt"]
    assert {q: text.negated_terms(q) for q in queries} == {q: [] for q in queries}


def test_measure_words_do_not_truncate_compound_nouns():
    # "piece" is in _MEASURE (for "100 pieces"), so it ends the scope even without a number and
    # the excluded thing loses its head. "face shield without nose piece" is a dev query; its
    # term "nose" makes any shield that "covers the nose" a violation.
    assert text.negated_terms("face shield without nose piece") == ["nose piece"]
    assert text.negated_terms("bluetooth headset without ear piece") == ["ear piece"]


@pytest.mark.parametrize(
    "doc, term",
    [
        ("Back to Nature Trail Mix, Non-GMO Cashew Almond Pistachio Blend, 9 Ounce", "almonds"),
        ("Bath Tub Mat with Non Slip Suction Cup PVC Cushion", "suction cups"),
        ("BELLA Classic Rotating Non-Stick Belgian Waffle Maker", "belgian"),
        ("Clear Non-Nano Zinc Oxide Mineral Sunscreen", "zinc"),
        ("Wood Rolling Pin Non-stick Easy Handle", "handles"),
    ],
)
def test_doc_side_non_negates_only_the_next_word(doc, term):
    # In product titles "Non-X" is a one-word prefix ("Non-Slip", "Non-GMO", "Non-Stick"), as the
    # query side already assumes (max_len 1 for "non"). The document side lets it reach four
    # tokens, so these products, which plainly contain the term, count as not mentioning it.
    # All five are shortened from judged dev pairs of dev negation queries.
    assert text.mentions_term(doc, term)


@pytest.mark.parametrize(
    "doc, term",
    [
        ("Mixed Nuts, Salted, Gluten-Free", "nuts"),
        ("RAZE Energy Drink, 300mg Caffeine, Zero Calories, Sugar Free Energy Drink", "caffeine"),
        ("Silk Almond Milk, Unsweetened Vanilla, Dairy-Free, Vegan", "milk"),
    ],
)
def test_doc_side_free_lists_need_a_conjunction(doc, term):
    # _negated_positions documents '"X, Y and Z free"' and the query side joins a comma only
    # inside an "A, B and C" list, but the document walk accepts a bare comma chain. Amazon
    # titles are comma-separated attribute lists, so any item a few commas before "...-Free" is
    # read as negated. The last two are shortened from judged dev pairs of "energy drinks
    # without caffeine" and "+dark +chocolate +peanuts not milk" (both Irrelevant), counted clean.
    assert text.mentions_term(doc, term)


def _negated_positions_reference(toks: list[str]) -> set[int]:
    """The module's document-side rules, re-derived, with one change: a "free" list needs a
    conjunction ("X, Y and Z free"), as the docstring and the query side say.

    Updated with the module's later fixes ("non" negates one word, "except for", "with or
    without", copula and punctuation before "not included"), so that the counterfactual below
    isolates the free-list rule. Before the update, every pair with a far "Non-" flipped too.
    """
    n, marked = len(toks), set()
    for i, tok in enumerate(toks):
        if not text._is_content(tok):
            continue
        for k in range(i - 1, max(-1, i - 5), -1):
            back = toks[k]
            if (
                back == "without"
                and k >= 2
                and toks[k - 1] in text._COORD
                and toks[k - 2] == "with"
            ):
                break  # "with or without X" offers both
            if (back in text._PREFIX_CUES and (back != "non" or k == i - 1)) or (
                k > 0 and (back, toks[k - 1]) in {("of", "free"), ("from", "free"), ("for", "except"), ("for", "excluding")}
            ):  # fmt: skip
                marked.add(i)
                break
            if not back[:1].isalnum() or back in text._CLAUSE_BREAKS:
                break
        # The conjunction must be the separator before the last conjunct ("A, B and C free").
        # An "and" anywhere earlier is not enough: on judged dev pairs that weaker rule hides
        # three real violations, e.g. "Skillet with Stay Cool Handle and Granite Coating, PFOA
        # Free" for "10" cast iron skillet without handle" and "Coconut Water & Mimosa Flower,
        # Paraben Free" for "shampoo without water".
        j, last = i + 1, None
        while j < n:
            if toks[j] == "free":
                compound = j + 1 < n and toks[j + 1] in text._FREE_COMPOUNDS
                if (last is None or last in text._COORD) and not compound:
                    marked.add(i)
                break
            if toks[j] not in text._COORD and toks[j] != ",":
                break
            if toks[j] == "," and toks[j + 1 : j + 2] and toks[j + 1] in text._COORD:
                j += 1  # the Oxford comma: ", and" is one separator
            last = toks[j]
            j, words = j + 1, 0
            while j < n and words < 2 and text._is_content(toks[j]):
                j, words = j + 1, words + 1
            if not words:
                break
        j = i + 1
        while j < n and toks[j] in {"is", "are", "was", "were", "(", "-", "–", "—", ":", ","}:
            j += 1
        postposed = j + 1 < n and toks[j] == "not" and toks[j + 1] in text._POSTPOSED
        if toks[j : j + 2] == ["sold", "separately"] or postposed:
            marked.add(i)
    return marked


@pytest.mark.parametrize(
    "doc",
    [
        "Gluten, Dairy & Soy Free Crackers",
        "Nut-Free Energy Bar. Brand: Kind.",
        "No artificial colors or flavors, with handle",
        "Bike light, 2X CR2032 Lithium Battery (Not Included)",
        "Flashlight. Batteries sold separately.",
        "Sugar Free Gum. Free Shipping",
        "Free of gluten and dairy, organic oats",
        "Mixed Nuts, Salted, Gluten-Free",
        "Non-GMO Cashew Almond Blend",
        "Drone with/without Camera. Batteries are not included.",
    ],
)
def test_reference_document_rules_agree_with_the_module_without_comma_chains(doc):
    toks = text._parse_tokens(doc)
    assert _negated_positions_reference(toks) == text._negated_positions(toks)


@pytest.mark.parametrize(
    "doc, term",
    [
        ("Dark Chocolate Chips, Stevia Sweetened, No Added Sugar", "sugar"),
        ("Protein Shaker Bottle, No Blending Ball Needed", "ball"),
        ("Canning Lids Only No Bands or Rings", "rings"),
        ("Non-Slip Bath Mat", "slip"),
        ("Nut-Free Energy Bar", "nuts"),
        ("Bike Light (Batteries Not Included)", "batteries"),
    ],
)
def test_doc_side_masking_that_a_fix_must_keep(doc, term):
    assert not text.mentions_term(doc, term)


def test_template_labels_do_not_count_as_mentions():
    # mentions_term reads doc_text(), whose labels "Brand:" and "Color:" are words too. Any
    # product with a brand or color field then "mentions" brand or color.
    tote = text.doc_text({"title": "Canvas Tote Bag", "brand": "Acme", "color": "Red"})
    gel = text.doc_text({"title": "Styling Hair Gel", "brand": "Got2b", "color": "Clear"})
    assert not text.negation_violated("tote bag without brand", tote)
    assert not text.negation_violated("hair gel without color", gel)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_negation_parser_invariants_on_random_queries(seed):
    rng = random.Random(seed)
    for _ in range(2000):
        q = _random_query(rng)
        terms = text.negated_terms(q)
        assert len(terms) == len(set(terms)), q
        assert text.negated_terms(q.upper()) == terms, q
        assert text.negated_terms(html.escape(q)) == terms, q
        assert text.negated_terms("  " + q.replace(" ", " \t ") + "  ") == terms, q
        toks = text._parse_tokens(q)
        for term in terms:
            words = term.split()
            assert any(toks[p : p + len(words)] == words for p in range(len(toks))), (q, term)
            for w in words:
                vitamin_letter = words[0] == "vitamin" and len(w) == 1
                assert text._is_content(w) or vitamin_letter, (q, term)
        assert set(text.checkable_terms(q)) <= set(terms), q
        assert not text.negation_violated(q, q), q  # a query never violates itself
        assert text.query_slices(q)["negation"] == bool(terms), q


@pytest.mark.parametrize("seed", [0, 1])
def test_query_slices_are_a_function_of_the_cleaned_text(seed):
    rng = random.Random(seed)
    for _ in range(2000):
        q = _random_query(rng)
        s = text.query_slices(q)
        assert s == text.query_slices(text.clean_field(q)) == text.query_slices(q.upper()), q
        assert s == text.query_slices(html.escape(q)), q
        assert s["hard"] == (s["negation"] or s["number_unit"] or s["long"]), q


# ------------------------------------------------------------------------------- number/unit


@pytest.mark.parametrize(
    "query",
    [
        "brita extra large 18-cup bpa free filtered water dispenser",  # dev
        "1-inch couplings without stops",  # dev
        "calvin klein mens 3-pack classic brief",  # train
        "15-inch macbook pro",  # train
        "230-lbs weight base",  # train
        "cable for dog 60-feet",  # train
    ],
)
def test_hyphenated_number_units_count(query):
    # "12 pack" counts but "12-pack" does not: the pattern allows only whitespace between the
    # number and the unit, and the tokenizer path never sees these strings.
    assert text.has_number_unit(query)


@pytest.mark.parametrize(
    "query",
    [
        "25 hp evinrude coil",
        "1/2 horsepower garbage disposal without power cord",
        "lg 0.9 cu ft microwave",
        "1.7 cubic ft mini fridge without freezer",
        "75 carat diamond rings",
        "10$ gift card",
        "rubber rafts for fishing 200$",
        "10 micron fuel filter 6an without regulator",
        "600 gsm towel set",
        "kitten bottles for nursing for 2 week old kittens",
    ],
)
def test_common_units_from_dev_queries_count(query):
    # Every query here is a dev query with a number and a unit that the rule misses: horsepower,
    # cubic feet, carats, a trailing "$", microns, gsm, weeks. Train has the same forms (rules
    # were frozen on train): "1/2 hp garbage disposals...", "arctic king 7 cu ft chest freezer".
    assert text.has_number_unit(query)


@pytest.mark.parametrize("seed", [0, 1])
def test_has_number_unit_ignores_case_and_entities(seed):
    rng = random.Random(seed)
    units = ["oz", "ft", "pack", "gb", "inch", "in", "x", "k", "lbs", "%", '"', "'", "pcs", "year"]
    for _ in range(2000):
        q = " ".join(
            rng.choice(["tv", "case", str(rng.randint(0, 99)), rng.choice(units), "4 in 1", "$5"])
            for _ in range(rng.randint(1, 6))
        )
        want = text.has_number_unit(q)
        assert text.has_number_unit(q.upper()) == want, q
        assert text.has_number_unit(html.escape(q)) == want, q


# ------------------------------------------------------------------------------------ data

_have_prepared = all(
    (config.prepared_dir() / name).exists()
    for name in ("us_train_dev.parquet", "us_test_candidates.parquet", "us_products.parquet")
)
# A fresh cache, not just an existing one: a stale cache silently fed version-1 text to these
# tests (review 2). Stale means skip here; test_text.py's freshness test is the one that fails.
needs_data = pytest.mark.skipif(
    not (_have_prepared and text.catalog_cache_status()["fresh"]),
    reason="needs the prepared ESCI files and a fresh cleaned catalog (`uv run esci text cache`)",
)


@pytest.fixture(scope="module")
def dev_negation_pairs():
    """Judged dev pairs of the dev negation slice, with tbc text and the violation flag."""
    pl = pytest.importorskip("polars")
    from esci_search import runs

    slices = text.slice_table("dev")
    queries = slices.filter(pl.col("negation")).select("query_id")
    pairs = (
        runs.candidates("dev")
        .join(queries, on="query_id")
        .join(runs.labels("dev"), on=["query_id", "product_id"])
    )
    fields = text.product_frame(columns=["title", "brand", "color"]).filter(
        pl.col("product_id").is_in(pairs["product_id"].unique().implode())
    )
    pairs = pairs.join(fields, on="product_id", how="left")
    docs = text.doc_texts(pairs.select("title", "brand", "color"), "tbc")
    pairs = pairs.with_columns(doc=docs)
    violated = [text.negation_violated(q, d) for q, d in pairs.select("query", "doc").iter_rows()]
    return pairs.with_columns(violated=pl.Series(violated))


@pytest.mark.data
@needs_data
def test_full_catalog_doc_text_scalar_equals_bulk():
    tbc = text.product_frame(columns=["title", "brand", "color"]).drop("product_id")
    rows = tbc.to_dicts()
    bulk = text.doc_texts(tbc, "tbc").to_list()
    mismatched = [i for i, (b, r) in enumerate(zip(bulk, rows)) if b != text.doc_text(r, "tbc")]
    assert mismatched == [] and len(bulk) == 1_215_854
    sample = text.product_frame().drop("product_id").sample(n=100_000, seed=0)
    rows = sample.to_dicts()
    for template in text.TEMPLATES:
        assert text.doc_texts(sample, template).to_list() == [
            text.doc_text(r, template) for r in rows
        ], template


@pytest.mark.data
@needs_data
def test_catalog_cache_is_fresh_and_idempotent_on_spread_slices():
    pl = pytest.importorskip("polars")
    source = config.prepared_dir() / "us_products.parquet"
    for offset in (0, 300_000, 600_000, 900_000, 1_190_000):
        raw = pl.scan_parquet(source).slice(offset, 25_000)
        raw = raw.select("product_id", *text.PRODUCT_FIELDS.values()).collect()
        cached = pl.scan_parquet(text.products_clean_path()).slice(offset, 25_000).collect()
        assert cached["product_id"].to_list() == raw["product_id"].to_list()
        for name, column in text.PRODUCT_FIELDS.items():
            clean = text.clean_bullets if name == "bullets" else text.clean_field
            values = cached[name].to_list()
            assert values == [clean(v) for v in raw[column].to_list()], (offset, name)
            assert values == [clean(v) for v in values], (offset, name)


@pytest.mark.data
@needs_data
def test_bm25s_agreement_on_real_queries_and_catalog_text():
    pl = pytest.importorskip("polars")
    bm25s = pytest.importorskip("bm25s")
    stemmer_module = pytest.importorskip("Stemmer")
    from esci_search import runs

    texts = []
    for split in ("train", "dev"):
        texts += runs.candidates(split).unique("query_id")["query"].to_list()
    catalog = pl.scan_parquet(text.products_clean_path()).slice(500_000, 20_000).collect()
    texts += text.doc_texts(catalog, "tbcb").to_list()
    theirs = bm25s.tokenize(  # tokenize() cleans its input now (review 2)
        [text.lexical_normalize(text.clean_field(t)) for t in texts],
        token_pattern=text.TOKEN_PATTERN,
        stopwords="en",
        stemmer=stemmer_module.Stemmer("english"),
        return_ids=False,
        show_progress=False,
    )
    assert text.tokenize_many(texts) == theirs


@pytest.mark.data
@needs_data
def test_slice_counts_reproduce_by_brute_force():
    pl = pytest.importorskip("polars")
    from esci_search import runs

    committed = json.loads((config.results_dir() / "slices.json").read_text(encoding="utf-8"))
    for split in ("train", "dev", "test"):
        per_query = (
            runs.candidates(split)
            .group_by("query_id")
            .agg(pl.col("query").first(), pl.col("query").n_unique().alias("variants"))
        )
        assert (per_query["variants"] == 1).all()  # one text per query id
        flags = [text.query_slices(q) for q in per_query["query"].to_list()]
        counts = {s: sum(f[s] for f in flags) for s in text.SLICES}
        assert per_query.height == committed["splits"][split]["n_queries"], split
        assert counts == {s: committed["splits"][split][s]["n"] for s in text.SLICES}, split


@pytest.mark.data
@needs_data
def test_long_rule_rederives_from_dev():
    np = pytest.importorskip("numpy")
    lengths = text.slice_table("dev")["n_tokens"].to_numpy()
    assert np.quantile(lengths, text.LONG_QUANTILE) == 6.0
    assert int(np.ceil(np.quantile(lengths, text.LONG_QUANTILE))) == text.LONG_MIN_TOKENS
    assert [int((lengths == k).sum()) for k in (4, 5, 6, 7)] == [1013, 619, 313, 136]
    assert int((lengths >= text.LONG_MIN_TOKENS).sum()) == 577


@pytest.mark.data
@needs_data
def test_negation_metric_numbers_in_the_docs_reproduce(dev_negation_pairs):
    # Rewritten in the fix pass after review 2. The docs now render these numbers from
    # results/slices.json (test_text.py pins docs to results), so this recomputes the committed
    # numbers by brute force. The old hard-coded values averaged the rates over every negation
    # query; the metric's denominator is the queries with a checkable term (scored).
    pl = pytest.importorskip("polars")
    np = pytest.importorskip("numpy")
    metric = json.loads((config.results_dir() / "slices.json").read_text(encoding="utf-8"))[
        "negation_metric"
    ]
    pairs = dev_negation_pairs
    assert (pairs.height, pairs["query_id"].n_unique()) == (
        metric["judged_pairs"],
        metric["negation_queries"],
    )
    queries = pairs.unique("query_id").select("query_id", "query")
    checkable = [qid for qid, q in queries.iter_rows() if text.checkable_terms(q)]
    assert len(queries) - len(checkable) == metric["queries_without_checkable_term"]
    scored = pairs.filter(pl.col("query_id").is_in(checkable))
    assert (scored.height, int(scored["violated"].sum())) == (
        metric["scored_pairs"],
        metric["violating_pairs"],
    )
    for name, flag in (("violating", True), ("clean", False)):
        sub = scored.filter(pl.col("violated") == flag)["esci_label"]
        assert metric["label_mix"][name]["n"] == sub.len()
        shares = {k: round(float((sub == k).mean()), 4) for k in "ESCI"}
        assert metric["label_mix"][name]["shares"] == shares
    gain = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
    per_query = scored.group_by("query_id").agg("esci_label", "violated")
    random_top1, best, worst, expected = [], [], [], []
    for labels, violated in per_query.select("esci_label", "violated").iter_rows():
        g = [gain[x] for x in labels]
        top = [v for x, v in zip(g, violated) if x == max(g)]
        random_top1.append(np.mean(violated))
        best.append(all(top))
        worst.append(any(top))
        expected.append(np.mean(top))
    rates = metric["top1_violation_rate"]
    assert rates == {
        "random": round(float(np.mean(random_top1)), 4),
        "label_perfect_expected": round(float(np.mean(expected)), 4),
        "label_perfect_best_order": round(float(np.mean(best)), 4),
        "label_perfect_worst_order": round(float(np.mean(worst)), 4),
    }


@pytest.mark.data
@needs_data
def test_dev_violations_hidden_by_a_far_non_cue(dev_negation_pairs):
    # Counterfactual: fuse "non" onto the next word ("Non-GMO Cashew" -> "NonGMO Cashew"), so
    # "non" negates exactly one word, as on the query side. Any pair whose flag changes was
    # hidden by "non" reaching 2-4 tokens. Found: 15 dev pairs (E 5, S 2, I 8), 14 of them real
    # misses ("trail mix without almonds" vs "Non-GMO Cashew Almond Pistachio Blend").
    fuse = re.compile(r"\b(non)[\s\-]+(?=[^\W_])", re.IGNORECASE)
    flips = []
    for query, doc, label, violated in dev_negation_pairs.select(
        "query", "doc", "esci_label", "violated"
    ).iter_rows():
        fused = fuse.sub(r"\1", doc)
        if fused == doc:
            continue
        counterfactual = any(text.mentions_term(fused, t) for t in text.checkable_terms(query))
        if counterfactual != violated:
            flips.append((label, query, doc[:90]))
    assert flips == []


@pytest.mark.data
@needs_data
def test_dev_violations_hidden_by_comma_only_free_lists(dev_negation_pairs, monkeypatch):
    # Counterfactual: the reference rules (a "free" list needs a conjunction). Found: 5 dev
    # pairs, all real violations counted as clean, e.g. "energy drinks without caffeine" vs
    # "RAZE ... 300mg Caffeine, Zero Calories, Sugar Free Energy Drink". Fixed in the 14:31
    # revision; the reference now also carries the module's other fixes (see its docstring).
    pairs = dev_negation_pairs
    monkeypatch.setattr(text, "_negated_positions", _negated_positions_reference)
    reference = [text.negation_violated(q, d) for q, d in pairs.select("query", "doc").iter_rows()]
    monkeypatch.undo()
    flips = [
        (label, query, doc[:90])
        for (query, doc, label, violated), ref in zip(
            pairs.select("query", "doc", "esci_label", "violated").iter_rows(), reference
        )
        if ref != violated
    ]
    assert flips == []


@pytest.mark.data
@needs_data
def test_fragment_negation_sample_reproduces():
    # Rewritten in the fix pass after review 2. A seeded draw over the slice changes whenever
    # the slice does (it did: 6 of 30 queries), so the judged samples are pinned by query id
    # in results/negation_precision.json. Check that the fresh draw is what its recorded
    # procedure returns from the current dev negation slice, and that every judged query is
    # still in the slice with the text and terms that were judged.
    pl = pytest.importorskip("polars")
    from esci_search import runs

    precision = json.loads(
        (config.results_dir() / "negation_precision.json").read_text(encoding="utf-8")
    )
    flagged = text.slice_table("dev").filter(pl.col("negation"))
    slice_ids = set(flagged["query_id"].to_list())
    procedure = precision["samples"]["current"]["procedure"]
    excluded = {e["query_id"] for e in procedure["excluded"]}
    assert set(procedure["population_query_ids"]) == slice_ids - excluded
    drawn = (
        pl.DataFrame({"query_id": sorted(slice_ids - excluded)})
        .sample(n=procedure["n"], seed=procedure["seed"], shuffle=True)["query_id"]
        .to_list()
    )
    assert [i["query_id"] for i in precision["samples"]["current"]["items"]] == drawn
    texts = dict(runs.candidates("dev").unique("query_id").select("query_id", "query").iter_rows())
    for sample in precision["samples"].values():
        for item in sample["items"]:
            assert item["query_id"] in slice_ids, item
            assert texts[item["query_id"]] == item["query"]
            assert text.negated_terms(item["query"]) == item["terms"], item


@pytest.mark.data
@needs_data
def test_post_freeze_bed_size_fix_changes_no_slice_flag(monkeypatch):
    from esci_search import runs

    for split in ("train", "dev", "test"):
        queries = runs.candidates(split).unique("query_id")["query"].to_list()
        now = [bool(text.negations(q)) for q in queries]
        with monkeypatch.context() as m:
            m.setattr(text, "_NOT_CONTENT", text._NOT_CONTENT - {"twin", "queen", "king"})
            before = [bool(text.negations(q)) for q in queries]
        assert now == before, split


@pytest.mark.data
@needs_data
def test_every_negations_source_query_contains_without_or_not():
    pl = pytest.importorskip("polars")
    from esci_search import runs

    for split in ("train", "dev"):
        queries = (
            runs.candidates(split)
            .unique("query_id")
            .filter(pl.col("source") == "negations")["query"]
            .to_list()
        )
        assert queries and all(re.search(r"\b(without|not)\b", q.lower()) for q in queries)


@pytest.mark.data
@needs_data
def test_real_queries_keep_terms_mentioned_only_in_their_negation():
    from esci_search import runs

    bad = []
    for split in ("train", "dev"):
        for q in runs.candidates(split).unique("query_id")["query"].to_list():
            for term in text.negated_terms(q):
                if _runs(q, term) == 1 and term not in text.checkable_terms(q):
                    bad.append(q)
    assert bad == []


@pytest.mark.data
@needs_data
def test_study_guide_catalog_table_markup_and_entity_counts():
    # docs/study/text.md section 2.5 said brand has 0 rows with markup and color has 0 rows with
    # entities. Raw us_products.parquet: brand "<p>Ryobi</p>"; color "Brass &amp; Copper" etc.
    # The guide's table is now rendered from results/text_catalog.json; this compares the
    # table's brand "Tags" and color "Entities" cells with an independent count (one regex pass
    # and html.unescape, not the cleaner's own step log). It used to assert the guide's zeros.
    pl = pytest.importorskip("polars")
    raw = pl.read_parquet(
        config.prepared_dir() / "us_products.parquet", columns=["product_brand", "product_color"]
    )
    brand_markup = sum(
        1
        for v in raw["product_brand"].drop_nulls().to_list()
        if "<" in v and any(text._replace_tag(m) != m.group(0) for m in text._TAG.finditer(v))
    )
    color_entities = sum(
        1 for v in raw["product_color"].drop_nulls().to_list() if "&" in v and html.unescape(v) != v
    )
    guide = (config.REPO_ROOT / "docs" / "study" / "text.md").read_text(encoding="utf-8")
    header = re.search(r"^\| Field \| Null \|.*\|$", guide, re.MULTILINE).group(0)
    columns = [c.strip() for c in header.strip("|").split("|")]
    cells = {}
    for field in ("brand", "color"):
        row = re.search(rf"^\| {field} \|.*\|$", guide, re.MULTILINE).group(0)
        cells[field] = dict(zip(columns, (c.strip() for c in row.strip("|").split("|"))))
    documented = (int(cells["brand"]["Tags"]), int(cells["color"]["Entities"]))
    assert (brand_markup, color_entities) == documented


@pytest.mark.data
@needs_data
def test_catalog_titles_keep_feet_and_inches_apart():
    pl = pytest.importorskip("polars")
    titles = pl.read_parquet(text.products_clean_path(), columns=["title"])["title"].to_list()
    rsq = "\N{RIGHT SINGLE QUOTATION MARK}"
    double_rsq = re.compile(rf"(?<![\d.])(\d+)\s*{rsq}{rsq}")  # 16’’ -> want "16 inch"
    feet_inches = re.compile(  # 9'6" -> want "9 ft 6 inch"
        r"(?<![\d.])(\d+)['\N{RIGHT SINGLE QUOTATION MARK}](\d+)\s*[\"\N{RIGHT DOUBLE QUOTATION MARK}]"
    )
    inch_as_feet, merged = 0, 0
    for t in titles:
        if rsq not in t and "'" not in t:
            continue
        normalized = text.lexical_normalize(t)
        m = double_rsq.search(t)
        if m and f"{m.group(1)} inch" not in normalized:
            inch_as_feet += 1
        m = feet_inches.search(t)
        if m and f"{m.group(1)} ft {m.group(2)} inch" not in normalized:
            merged += 1
    assert (inch_as_feet, merged) == (0, 0)


@pytest.mark.data
@needs_data
def test_number_unit_recall_on_train_and_dev_queries():
    # Reference: a number followed by a unit the module already lists, joined by a hyphen, or a
    # number followed by hp/horsepower, cu ft/cubic feet, carat, micron, gsm, ltr, tonne, or "$".
    from esci_search import runs

    unit = r"(?:inch(?:es)?|ft|feet|foot|pack|pk|count|ct|piece|pc|pcs|gallon|gal|cup|quart|qt|oz|ounce|lbs?|pound|volt|watt|amp|mm|cm|year|month)s?"
    reference = re.compile(
        rf"(?<![\w.])\d+(?:\.\d+)?(?:/\d+)?(?:\s*-\s*{unit}\b"
        r"|\s*(?:hp|horsepower|cu\.?\s*ft|cubic\s+f(?:ee|oo)?t|carats?|microns?|gsm|ltrs?|tonnes?)\b"
        r"|\s*\$)"
    )
    missed = []
    for split in ("train", "dev"):
        for q in runs.candidates(split).unique("query_id")["query"].to_list():
            if not text.has_number_unit(q) and reference.search(text.clean_field(q).lower()):
                missed.append((split, q))
    assert missed == []


@pytest.mark.data
@needs_data
def test_tbc_cross_encoder_length_matches_the_documented_template_lengths():
    # Originally: the audit's pair-length table (results/audit.json, the basis for max_len 64)
    # joins title, brand and color with spaces, while the model sees doc_text("tbc"), whose
    # labels and periods add about 6 WordPiece tokens (dev: p50 38 -> 44, share over 64 tokens
    # 3.9% -> 9.6%). That finding is about the audit module's template, which this fix pass may
    # not edit; tests/test_audit_review1.py::test_real_student_pair_truncation_matches_the_shared
    # _template tracks it there. The text module's side is fixed: the study guide (section 3)
    # now reports the tbc pair lengths from results/text_catalog.json, and this checks that
    # number on an independent 20,000-pair dev sample.
    np = pytest.importorskip("numpy")
    tokenizers = pytest.importorskip("tokenizers")
    hub = pytest.importorskip("huggingface_hub")
    from esci_search import runs

    try:
        path = hub.hf_hub_download(
            "cross-encoder/ms-marco-MiniLM-L6-v2", "tokenizer.json", local_files_only=True
        )
    except Exception:  # noqa: BLE001 - offline and not cached
        pytest.skip("cross-encoder tokenizer not cached")
    tok = tokenizers.Tokenizer.from_file(path)
    tok.no_truncation()
    tok.no_padding()
    facts = json.loads((config.results_dir() / "text_catalog.json").read_text(encoding="utf-8"))
    documented = facts["tbc_pair_tokens_train_dev"]
    pairs = runs.candidates("dev").sample(n=20_000, seed=0)
    fields = text.product_frame(columns=["title", "brand", "color"])
    pairs = pairs.join(fields, on="product_id", how="left")
    docs = text.doc_texts(pairs.select("title", "brand", "color"), "tbc").to_list()
    encoded = tok.encode_batch(list(zip(pairs["query"].to_list(), docs)))
    lengths = np.array([len(e.ids) for e in encoded])
    over_64 = float((lengths > 64).mean())
    assert abs(over_64 - documented["over_max_len"]["64"]) < 0.01, (over_64, documented)
    assert abs(float(np.median(lengths)) - documented["p50"]) <= 1, (np.median(lengths), documented)
