"""Tests for the shared text layer: cleaning, templates, lexical tokens and query understanding.

Agent-written (2026-10-28). The default tests are synthetic, plus checks that the committed
results files and the generated doc blocks agree with each other and with the code. The `data`
tests check the cleaned catalog cache and the slice tables, and skip until the prepared ESCI
files (and, where needed, a fresh cache from `uv run esci text cache`) exist.
"""

import json

import pytest

from esci_search import config, text

# ---------------------------------------------------------------------------------- cleaning

CLEAN_CASES = [
    (None, ""),
    (float("nan"), ""),
    ("", ""),
    ("  Hello \n\t World  ", "Hello World"),
    ("<p><strong>BACK TO BAZIC</strong></p><p>Our goal</p>", "BACK TO BAZIC Our goal"),
    ("Color:<br>Red<BR/>Blue< br >Green</br>Black", "Color: Red Blue Green Black"),
    ("<b>Size</b>: 10", "Size: 10"),  # inline tags render without a space
    ('<p style="color:red">Soft</p>', "Soft"),
    ("Tom &amp; Jerry &quot;Classic&quot; 8&#39;&#39;", "Tom & Jerry \"Classic\" 8''"),
    ("Black &amp;amp;amp;amp; Decker", "Black & Decker"),  # escaped four times over
    ("&lt;p&gt;Escaped tags&lt;/p&gt;", "Escaped tags"),
    ("Aries Mu <Revival Ver.> [Saint Seiya]", "Aries Mu <Revival Ver.> [Saint Seiya]"),
    ("<I Love You> mug", "<I Love You> mug"),  # a known tag name, but not tag-shaped
    ("use when a < b and c > d", "use when a < b and c > d"),
    ("ｗｉｒｅｌｅｓｓ mouse™", "wireless mouseTM"),  # NFKC
    ("a＜br＞b", "a b"),  # NFKC makes the tag, the next pass strips it
    ("zero\N{ZERO WIDTH SPACE}width soft\xadhyphen", "zerowidth softhyphen"),
    ("Sam\N{LEFT-TO-RIGHT MARK}sung \N{RIGHT-TO-LEFT ISOLATE}Galaxy", "Samsung Galaxy"),
    ("nbsp&nbsp;here", "nbsp here"),
    ("<!-- hidden -->Visible", "Visible"),
    ("Black &" + "amp;" * 13 + " Decker", "Black & Decker"),  # 13 levels: one pass each
    ("Men\x92s Shoes \x96 13.3\x94 Laptop", ("Men\N{RIGHT SINGLE QUOTATION MARK}s Shoes "
     "\N{EN DASH} 13.3\N{RIGHT DOUBLE QUOTATION MARK} Laptop")),  # cp1252 read as Latin-1
    ("Weather\x85", "Weather..."),  # \x85 is an ellipsis, not a line break
    ("8\N{LATIN SMALL LETTER A WITH CIRCUMFLEX}\N{EURO SIGN}\x9d Bench", "8\N{LATIN SMALL LETTER A WITH CIRCUMFLEX}\N{EURO SIGN} Bench"),
    ("Compatible with Verizon 5G&LTE", "Compatible with Verizon 5G&LTE"),
]  # fmt: skip


@pytest.mark.parametrize("raw, want", CLEAN_CASES)
def test_clean_field(raw, want):
    assert text.clean_field(raw) == want


@pytest.mark.parametrize("raw", [raw for raw, _ in CLEAN_CASES])
def test_clean_field_is_idempotent(raw):
    once = text.clean_field(raw)
    assert text.clean_field(once) == once


def test_clean_field_treats_every_real_nan_as_missing():
    np = pytest.importorskip("numpy")
    for nan in (float("nan"), np.float64("nan"), np.float32("nan"), np.float16("nan")):
        assert text.clean_field(nan) == "" and text.clean_bullets(nan) == ""
    assert text.clean_field(0) == "0" and text.clean_field(np.int64(7)) == "7"


def test_clean_field_raises_instead_of_returning_a_half_cleaned_string():
    with pytest.raises(ValueError, match="fixpoint"):
        text.clean_field("&" + "amp;" * (text._MAX_PASSES + 5) + "x")


@pytest.mark.parametrize(
    "raw, want",
    [
        (None, ""),
        (
            "Soft cotton\nMachine washable.\n\n  Imported  ",
            "Soft cotton. Machine washable. Imported.",
        ),
        ("<ul><li>One</li><li>Two!</li></ul>", "One. Two!"),
        ("Includes:\n2 pans", "Includes: 2 pans."),
    ],
)
def test_clean_bullets_keeps_bullet_boundaries(raw, want):
    assert text.clean_bullets(raw) == want


# --------------------------------------------------------------------------------- templates

FIELDS = {
    "title": "Hydro Flask Bottle",
    "brand": "Hydro Flask",
    "color": "Black",
    "bullets": "Cold. No leaks.",
    "description": "Great bottle",
}


@pytest.mark.parametrize(
    "template, want",
    [
        ("t", "Hydro Flask Bottle."),
        ("tbc", "Hydro Flask Bottle. Brand: Hydro Flask. Color: Black."),
        (
            "tbcb",
            "Hydro Flask Bottle. Brand: Hydro Flask. Color: Black. Bullets: Cold. No leaks.",
        ),
        (
            "tbcd",
            "Hydro Flask Bottle. Brand: Hydro Flask. Color: Black. Description: Great bottle.",
        ),
    ],
)
def test_doc_text_templates(template, want):
    assert text.doc_text(FIELDS, template) == want


def test_doc_text_default_is_title_brand_color():
    assert text.DEFAULT_TEMPLATE == "tbc"
    assert text.doc_text(FIELDS) == text.doc_text(FIELDS, "tbc")


def test_doc_text_skips_empty_fields_without_dangling_labels():
    fields = {"title": "Pencils (Pack of 12)", "brand": "", "color": None}
    assert text.doc_text(fields, "tbc") == "Pencils (Pack of 12)."
    fields = {"title": "Mug", "brand": None, "color": "Red", "description": None}
    assert text.doc_text(fields, "tbcd") == "Mug. Color: Red."
    empty = {"title": None, "brand": "", "color": None, "bullets": ""}
    assert text.doc_text(empty, "tbcb") == ""


def test_doc_text_adds_no_second_period():
    fields = {"title": "Wow!", "brand": "Acme Inc.", "color": None}
    assert text.doc_text(fields) == "Wow! Brand: Acme Inc."
    assert text.doc_text({"title": "Size:", "brand": "X", "color": None}) == "Size: Brand: X."


@pytest.mark.parametrize(
    "fields, template",
    [
        ({}, "tbcb"),
        ({"title": "Mug", "color": "Red"}, "tbcd"),  # brand and description absent
        ({"product_title": "Mug", "product_brand": "Acme", "product_color": "Red"}, "tbc"),
    ],
)
def test_doc_text_raises_on_a_missing_key(fields, template):
    # A serving dict keyed "product_brand" must fail, not silently drop the brand; the bulk
    # path raises on a missing column the same way.
    with pytest.raises(KeyError, match="is missing"):
        text.doc_text(fields, template)


def test_unknown_template_raises():
    with pytest.raises(KeyError):
        text.doc_text(FIELDS, "tb")


def test_bulk_doc_texts_match_scalar_byte_for_byte():
    pl = pytest.importorskip("polars")
    rows = [
        FIELDS,
        {"title": "", "brand": "", "color": "", "bullets": "", "description": ""},
        {
            "title": "Wow!",
            "brand": "Acme Inc.",
            "color": "",
            "bullets": "One. Two!",
            "description": "Ends?",
        },
        {"title": "Size:", "brand": "X", "color": "Blue,", "bullets": "", "description": "café ½"},
        {
            "title": "Pokémon Cards",
            "brand": None,
            "color": None,
            "bullets": None,
            "description": None,
        },
        {"title": "", "brand": "Only Brand", "color": "", "bullets": "", "description": ""},
    ]
    frame = pl.DataFrame(rows, schema={c: pl.String for c in text.PRODUCT_FIELDS})
    for template in text.TEMPLATES:
        bulk = text.doc_texts(frame, template).to_list()
        scalar = [text.doc_text(r, template) for r in rows]
        assert bulk == scalar, template


# ---------------------------------------------------------------------------- lexical tokens


@pytest.mark.parametrize(
    "raw, want",
    [
        ("Hydro Flask 32oz", ["hydro", "flask", "32", "oz"]),
        ("32 OUNCES", ["32", "oz"]),
        ('55" TV', ["55", "inch", "tv"]),
        ("6' ladder", ["6", "ft", "ladder"]),
        ("2-in-1 laptop", ["2", "1", "laptop"]),  # "in" before a number is not inches
        ("65 in tv", ["65", "inch", "tv"]),
        ("Men's Running Shoes", ["men", "run", "shoe"]),
        ("Pokémon Trading Cards", ["pokemon", "trade", "card"]),
        ("w/o lid", ["without", "lid"]),
        ("w/ out lid", ["without", "lid"]),
        ("case w/ screen protector", ["case", "screen", "protector"]),
        ("faucet cartridge w/ o-ring", ["faucet", "cartridg", "o", "ring"]),  # with an O-ring
        ("pump w/o-rings", ["pump", "o", "ring"]),
        ("&#34;bed swing without stand&#34;", ["bed", "swing", "without", "stand"]),  # cleaned
        ("Sam\N{LEFT-TO-RIGHT MARK}sung", ["samsung"]),
        ("USB-C cable", ["usb", "c", "cabl"]),  # 1-character tokens are kept
        ("the bar with no nuts", ["bar", "nut"]),  # "the", "with", "no" are stopwords
        ("bar without nuts", ["bar", "without", "nut"]),  # "without" is not
        (None, []),
        ("", []),
    ],
)
def test_tokenize(raw, want):
    assert text.tokenize(raw) == want


def test_unit_spellings_meet():
    assert (
        text.tokenize("5 lbs") == text.tokenize("5 pounds") == text.tokenize("5lb") == ["5", "lb"]
    )
    assert text.tokenize("10 feet") == text.tokenize("10ft") == ["10", "ft"]


def test_tokenize_is_deterministic_and_matches_bulk():
    texts = ["Hydro Flask 32oz", None, "Pokémon & Men's 2-pack", "the quick brown fox"] * 3
    assert [text.tokenize(t) for t in texts] == [text.tokenize(t) for t in texts]
    assert text.tokenize_many(texts) == [text.tokenize(t) for t in texts]


def test_stopwords_are_bm25s_english_list():
    stopwords = pytest.importorskip("bm25s.stopwords")
    assert text.STOPWORDS == frozenset(stopwords.STOPWORDS_EN)


def test_bm25s_tokenize_agrees_on_normalized_text():
    bm25s = pytest.importorskip("bm25s")
    stemmer_module = pytest.importorskip("Stemmer")
    texts = [
        "Hydro Flask 32oz Wide Mouth Bottle, Black",
        "Energy bar without nuts",
        'Samsung 55" 4K TV w/ remote',
        "Men's Running Shoes - Size 10",
        "Pokémon Trading Card Game: Sword & Shield",
        "&#34;bed swing without stand&#34;",
        "",
    ]
    ours = text.tokenize_many(texts)
    theirs = bm25s.tokenize(
        [text.lexical_normalize(text.clean_field(t)) for t in texts],
        token_pattern=text.TOKEN_PATTERN,
        stopwords="en",
        stemmer=stemmer_module.Stemmer("english"),
        return_ids=False,
        show_progress=False,
    )
    assert ours == theirs


# --------------------------------------------------------------------------------- negation

NEGATION_CASES = [
    # The spec's examples and the cue inventory.
    ("energy bar without nuts", ["nuts"]),
    ("gluten free bread", ["gluten"]),
    ("sugar-free gum", ["sugar"]),
    ("dairy and gluten free cookies", ["dairy", "gluten"]),
    ("gluten, dairy & soy free crackers", ["gluten", "dairy", "soy"]),
    ("organic gluten free bread", ["gluten"]),  # only the word right before "free"
    ("shampoo w/o sulfates", ["sulfates"]),
    ("mexican candy not spicy", ["spicy"]),
    ("cell phones that are not smartphones", ["smartphones"]),  # relative clause allowed
    ("4k tv non smart", ["smart"]),
    ("non-gmo snacks", ["gmo"]),
    ("no heat fireplace insert", ["heat"]),  # "no X" premodifies the product noun
    ("shoes no laces men", ["laces"]),  # audience words end the scope
    ("utz chips no salt added", ["salt"]),
    ("full bed frame no box spring needed", ["box spring"]),  # the participle brackets it
    ("bed frame without headboard queen", ["headboard"]),  # sizes end the scope
    ("batteries not included toys", ["batteries"]),  # postposed: the word before "not"
    ("cordless phone without answering machine 4 handsets", ["answering machine"]),
    ("hard boiled eggs without the shell", ["shell"]),
    ("multivitamin without vitamin a", ["vitamin a"]),
    ("headphones without wire and no noise", ["wire", "noise"]),
    ("dog food without chicken or beef for small dogs", ["chicken", "beef"]),
    ("desk chair without wheels cheap", ["wheels"]),  # a plural head ends the phrase
    ("syringe without needle qty 1", ["needle"]),
    ("toy bundle except for dolls", ["dolls"]),
    ("crackers free of artificial colors", ["artificial colors"]),
    ("coffee mug without lid black", ["lid"]),  # a trailing colour is another constraint
    ("siringes medical without needle large", ["needle"]),
    ("stickers without white outline", ["white outline"]),  # a leading colour stays
    ("trash can no lid", ["lid"]),  # "can" is a noun here, not an auxiliary
    ("short sleeve polo shirts for men no pocket", ["pocket"]),  # merch only blocks a leading no
    ("case w/o lid", ["lid"]),
    # Traps: no negated term.
    ("no-show socks", []),
    ("not for resale", []),
    ("free shipping", []),
    ("socks free shipping", []),
    ("hands free phone holder", []),
    ("kindle books free", []),  # free of charge
    ("free people dress", []),
    ("free standing mirror", []),
    ("i'm not special", []),
    ("proud not loud shirt", []),  # slogan on merchandise
    ("do not disturb sign", []),
    ("can't live without it", []),
    ("nothing about us without us", []),
    ("no 2 pencils", []),
    ("no. 2 pencils", []),
    ("lashes not too long", []),
    ("the subtle art of not giving a f", []),
    ("can't believe it's not butter spray", []),
    ("gazebo with or without screen", []),
    ("drone with/without camera", []),
    ("hate has no home here yard sign", []),  # "no" after an auxiliary: a sentence
    ("i have no idea what im doing mug", []),
    ("george not found hoodie", []),  # a slogan on merchandise
    ("'love not perfect inspirational family' canvas", []),
    ("mask not required sign", []),
    ("faucet cartridge w/ o-ring", []),
    ("zero sugar soda", []),  # "zero" is not a cue: zero turn mower, zero gravity chair
    ("anti fog mask", []),
    ("nonstick frying pan", []),  # fused forms are not parsed
    ("women without men", []),
    ("printer without", []),
    ("", []),
    (None, []),
]


@pytest.mark.parametrize("query, want", NEGATION_CASES)
def test_negated_terms(query, want):
    assert text.negated_terms(query) == want


@pytest.mark.xfail(
    strict=True, reason="titles look like constraints; no lexical rule separates them"
)
def test_known_limit_book_title():
    assert text.negated_terms("night without end") == []


def test_negations_report_the_cue():
    found = text.negations("headphones without wire and no noise")
    assert [(n.cue, n.terms) for n in found] == [("without", ("wire",)), ("no", ("noise",))]


@pytest.mark.parametrize(
    "doc, term, want",
    [
        ("Mixed Nuts, 16 oz", "nuts", True),
        ("Mixed Nut Energy Bar", "nuts", True),  # stems match
        ("Nut-Free Energy Bar", "nuts", False),  # negated in the document
        ("Energy Bars (nuts not included)", "nuts", False),
        ("Flashlight. Batteries sold separately.", "batteries", False),
        ("Bike light, 2X CR2032 Lithium Battery (Not Included)", "batteries", False),
        ("Whole wheat bread, contains gluten", "gluten", True),
        ("Gluten, Dairy & Soy Free Crackers", "dairy", False),
        ("No added sugar apple sauce", "sugar", False),
        ("Sugar Free Gum. Free Shipping", "sugar", False),
        ("No lid, with handle", "handle", True),  # the comma ends the "no" scope
        ("Cordless phone with answering machine", "answering machine", True),
        ("Answering service, machine washable", "answering machine", False),  # not contiguous
        ("Vitamin A 10000 IU", "vitamin a", True),
        ("Multivitamin with vitamin D and a zinc boost", "vitamin a", False),
        ("Bike Light. Batteries are not included.", "batteries", False),  # copula
        ("Hammock Chair (Stand is NOT Included)", "stand", False),
        ("Bike Light - Batteries - Not Included", "batteries", False),
        ("Paper Cups 12 oz. Lids are sold separately.", "lids", False),
        ("Lamp, Bulb: sold separately", "bulb", False),
        ("Mini Drone with/without Camera for Kids", "camera", True),  # offers both
        ("Gazebo with or without Netting", "netting", True),
        ("Drone without Camera", "camera", False),
        ("Non-GMO Cashew Almond Blend", "almonds", True),  # "non" negates one word
        ("Mixed Nuts, Salted, Gluten-Free", "nuts", True),  # a free list needs and/or
        ("Canvas Tote. Brand: Acme.", "brand", False),  # the template's label
        ("", "nuts", False),
    ],
)
def test_mentions_term(doc, term, want):
    assert text.mentions_term(doc, term) is want


@pytest.mark.xfail(strict=True, reason="lexical: 'peanut' is not the stem 'nut'")
def test_known_limit_peanut_is_a_nut():
    assert text.mentions_term("Peanut Butter Energy Bar", "nuts")


def test_negation_violated():
    assert text.negation_violated("energy bar without nuts", "Mixed Nut Energy Bar")
    assert not text.negation_violated(
        "energy bar without nuts", "Nut-Free Energy Bar. Brand: Kind."
    )
    assert not text.negation_violated("gluten free bread", "Gluten Free Bread")
    assert text.negation_violated("gluten free bread", "Wheat bread, contains gluten")
    assert not text.negation_violated("energy bar", "Mixed Nut Energy Bar")  # nothing negated


def test_self_mentioned_terms_are_not_checkable():
    # Every guitar kit mentions "guitar", so the term cannot separate violations from matches.
    query = "guitar starter kit without guitar"
    assert text.negated_terms(query) == ["guitar"]
    assert text.checkable_terms(query) == []
    assert not text.negation_violated(query, "Acoustic Guitar Starter Bundle Kit")
    assert text.checkable_terms("energy bar without nuts") == ["nuts"]


# ------------------------------------------------------------------------------- number/unit


@pytest.mark.parametrize(
    "query",
    [
        "10 ft hdmi cable",
        "4k tv",
        "hydroflask 32oz",
        "baby bibs 2 pack",
        "iphone 64gb",
        "16x20 frame",
        "24 x 24 towels",
        "$25 gift",
        "size 9 shoes",
        "pack of 6 socks",
        '55" tv',
        "6' ladder",
        "10k gold ring",
        "1080p camera",
        "100g protein",
        "3t dress",
        "3/4 inch hose",
        ".32 oz lip balm",
        "50% polyester",
        "12v battery",
        "dewalt 20 volt",
        "toddler 2xl shirt",
        "0.5cc syringe",
        "12-pack seltzer",
        "1 1/2 tablespoon",
        "1 tsp of grenetine",
        "1000 sq ft rug",
        "300 square feet carpet",
        "500 g coffee beans",
        "10 k gold earrings",
        "14kt gold chain",
        "100wh power bank",
        "100 tablets",
        "diy crystal mold set with159 pcs kit",  # a number glued after a word
        "gooseneck adapter12\N{RIGHT DOUBLE QUOTATION MARK}",
    ],
)
def test_number_unit_positive(query):
    assert text.has_number_unit(query)


@pytest.mark.parametrize(
    "query",
    [
        "iphone 11 case",
        "ps4 controller",
        "3m tape",
        "samsung 5g phone",
        "hdmi switcher 4 in 1 out",
        "1 a day vitamins",
        "5th wheel hitch",
        "90's music",
        "2020 calendar",
        "galaxy s9 case",
        "#2 pencils",
        "gluten free bread",
        "hd fire 8 tablet",  # a device: only plural "tablets" counts pills
        "hp 63xl ink cartridges",  # xl after two digits is an ink cartridge
        "pgi-280xl",
        "2a apparel",  # no glued "a"
        "mi 7a",
        "sweet 16 yard signs",
        "x100v camera",  # a short letter run is a model prefix, so 100v stays glued
        "samsung 5 g phone",
        "",
    ],
)
def test_number_unit_negative(query):
    assert not text.has_number_unit(query)


@pytest.mark.xfail(
    strict=True,
    reason="model numbers shaped like quantities: in train+dev, 5 of 7 glued-l queries are "
    "volumes or lengths (110l hamper) and 6 of 7 'N pc' queries count pieces",
)
@pytest.mark.parametrize("query", ["husqvarna 322l", "saints row 3 pc"])
def test_known_limit_model_numbers_shaped_like_quantities(query):
    assert not text.has_number_unit(query)


# ----------------------------------------------------------------- the slice metric's gate


def _toy_esci(root, monkeypatch):
    """A tiny ESCI_DATA: test and dev candidates, three products, a fresh cleaned catalog."""
    pl = pytest.importorskip("polars")
    monkeypatch.setenv("ESCI_DATA", str(root))
    monkeypatch.setenv("ESCI_LEDGER", str(root / "access_ledger.jsonl"))
    prepared = root / "prepared"
    prepared.mkdir(parents=True)
    pl.DataFrame(
        {
            "product_id": ["p1", "p2", "p3", "p4"],
            "product_title": [
                "Mixed Nut Energy Bar",
                "Nut-Free Energy Bar",
                "Wheat Bread, contains gluten",
                "Mouse",
            ],
            "product_brand": [None, "Kind", None, None],
            "product_color": [None, None, None, None],
            "product_bullet_point": [None, None, None, None],
            "product_description": [None, None, None, None],
        }
    ).write_parquet(prepared / "us_products.parquet")
    rows = {
        "query_id": [1, 1, 2, 2, 3],
        "query": ["energy bar without nuts"] * 2 + ["gluten free bread"] * 2 + ["mouse"],
        "query_norm": ["energy bar without nuts"] * 2 + ["gluten free bread"] * 2 + ["mouse"],
        "product_id": ["p1", "p2", "p3", "p2", "p4"],
        "source": ["negations"] * 4 + ["other"],
    }
    pl.DataFrame(rows).write_parquet(prepared / "us_test_candidates.parquet")
    train_dev = pl.DataFrame(rows).with_columns(
        role=pl.lit("dev"), esci_label=pl.Series(["E", "E", "I", "S", "E"])
    )
    train_dev.write_parquet(prepared / "us_train_dev.parquet")
    text.product_frame(build=True)
    return pl.DataFrame(
        {
            "query_id": [1, 1, 2, 2, 3],
            "product_id": ["p1", "p2", "p3", "p2", "p4"],
            "score": [2.0, 1.0, 1.0, 1.0, 0.0],  # q1: the nut bar on top; q2: a tie
        }
    )


def _ledger(root, entry: dict) -> None:
    with open(root / "access_ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def test_negation_violations_on_dev_are_tie_aware(tmp_path, monkeypatch):
    run = _toy_esci(tmp_path, monkeypatch)
    flags = text.negation_violations(run, "dev")
    got = dict(flags.select("query_id", "flagged@1").iter_rows())
    # q1 ranks the nut bar first; q2 ties wheat bread (violates) with a nut bar (clean): 1/2.
    # q3 has no negation, so it is not in the denominator.
    assert got == {1: 1.0, 2: 0.5}
    with pytest.raises(ValueError, match="no rows for 1"):
        text.negation_violations(run.filter(run["query_id"] != 2), "dev")


def test_test_violation_rate_needs_a_ledgered_family_read(tmp_path, monkeypatch):
    from esci_search import sealing

    run = _toy_esci(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(sealing, "open_test_qrels", lambda *a, **k: calls.append(a))
    with pytest.raises(PermissionError, match="family"):
        text.negation_violations(run, "test")
    path = tmp_path / "L7-test.parquet"
    run.write_parquet(path)
    digest = text._sha256_file(path)
    with pytest.raises(PermissionError, match="no family read"):
        text.sealed_negation_violations(path)  # empty ledger
    _ledger(tmp_path, {"purpose": "anchor:closed-form-random", "kind": "declared_exception",
                       "run_files": {str(path): digest}})  # fmt: skip
    _ledger(tmp_path, {"purpose": "family1", "kind": "family_read", "run_files": {"x": "0" * 64}})
    with pytest.raises(PermissionError, match="no family read"):
        text.sealed_negation_violations(path)  # not a family read, or another file
    _ledger(tmp_path, {"purpose": "family1", "kind": "family_read", "run_files": {"x": digest}})
    flags = text.sealed_negation_violations(path)
    assert dict(flags.select("query_id", "flagged@1").iter_rows()) == {1: 1.0, 2: 0.5}
    run.with_columns(score=run["score"] * 2).write_parquet(path)  # changed after the read
    with pytest.raises(PermissionError, match="no family read"):
        text.sealed_negation_violations(path)
    assert calls == []  # the gate reads the ledger; it never opens the sealed labels


def test_negation_metric_report_refuses_test(tmp_path, monkeypatch):
    _toy_esci(tmp_path, monkeypatch)
    with pytest.raises(PermissionError):
        text.negation_metric_report("test")


def test_product_frame_never_builds_unless_asked(tmp_path, monkeypatch):
    _toy_esci(tmp_path, monkeypatch)
    assert text.catalog_cache_status()["fresh"]
    assert text.product_frame(columns=["title"]).columns == ["product_id", "title"]
    sidecar = text.products_clean_path().with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    sidecar.write_text(json.dumps({**meta, "cleaning_sha256": "old"}), encoding="utf-8")
    status = text.catalog_cache_status()
    assert not status["fresh"] and "cleaning_sha256" in status["reason"]
    with pytest.raises(RuntimeError, match="esci text cache"):
        text.product_frame()
    assert text.product_frame(build=True).height == 4
    assert text.catalog_cache_status()["fresh"]


# ------------------------------------------------------------- committed results and docs


def test_generated_doc_blocks_match_the_committed_results():
    # Every number in the slices fragment and the study guide is rendered from results/ by
    # `uv run esci text docs`; a hand edit or a stale results file shows up here.
    assert text.stale_doc_blocks() == []
    for path in text.DOC_PATHS:
        assert "text:begin" in path.read_text(encoding="utf-8"), path


def test_committed_results_describe_the_current_cleaning_and_rules():
    slices, catalog, precision = text.read_results()
    assert catalog["cleaning_sha256"] == text.cleaning_fingerprint()
    assert catalog["clean_version"] == text.CLEAN_VERSION
    assert slices["long_rule"]["min_tokens"] == text.LONG_MIN_TOKENS
    # The recall audit judges exactly the dev negations-source queries the parser rejects.
    rejected = slices["splits"]["dev"]["negation_vs_esci_source"]["not_flagged_query_ids"]
    assert [i["query_id"] for i in precision["recall_audit"]["items"]] == rejected
    for item in precision["recall_audit"]["items"]:
        assert text.negated_terms(item["query"]) == [], item


@pytest.mark.parametrize("sample", ["v1", "current"])
def test_judged_samples_still_describe_the_parser(sample):
    # The verdicts judged the extracted terms; if a rule change moves them, re-judge.
    items = text.read_results()[2]["samples"][sample]["items"]
    stale = [(i["query"], i["terms"], text.negated_terms(i["query"])) for i in items]
    assert [s for s in stale if s[1] != s[2]] == []
    assert all(i["verdict"] in ("correct", "partial", "wrong") for i in items)
    assert all(("error" in i) == (i["verdict"] == "wrong") for i in items)


def test_fresh_precision_draw_reproduces_from_its_procedure():
    pl = pytest.importorskip("polars")
    current = text.read_results()[2]["samples"]["current"]
    procedure = current["procedure"]
    population = procedure["population_query_ids"]
    assert population == sorted(population)
    assert not set(population) & {e["query_id"] for e in procedure["excluded"]}
    drawn = (
        pl.DataFrame({"query_id": population})
        .sample(n=procedure["n"], seed=procedure["seed"], shuffle=True)["query_id"]
        .to_list()
    )
    assert [i["query_id"] for i in current["items"]] == drawn


def test_precision_summary_is_a_wilson_interval():
    items = [{"verdict": "correct"}] * 84 + [{"verdict": "partial"}] * 3
    items += [{"verdict": "wrong", "error": "title, slogan or name"}] * 13
    s = text.precision_summary(items)
    assert (s["n"], s["correct"], s["partial"], s["wrong"]) == (100, 84, 3, 13)
    assert s["strict"] == 0.84 and s["lenient"] == 0.87
    lo, hi = s["strict_ci"]
    assert (round(lo, 4), round(hi, 4)) == (0.7558, 0.899)  # Wilson, z = 1.96


# ----------------------------------------------------------------------- length and slices


def test_n_tokens_counts_typed_words():
    assert text.n_tokens("gluten free bread") == 3
    assert text.n_tokens("  bread - white  ") == 2  # a lone dash is not a word
    assert text.n_tokens("men's 3/4 sleeve") == 3
    assert text.n_tokens(None) == 0


def test_query_slices():
    assert text.LONG_MIN_TOKENS == 6
    s = text.query_slices("cell phones that are not smartphones")
    assert s == {"negation": True, "number_unit": False, "long": True, "hard": True}
    assert text.query_slices("hydroflask 32oz") == {
        "negation": False,
        "number_unit": True,
        "long": False,
        "hard": True,
    }
    assert text.query_slices("wireless mouse") == {
        "negation": False,
        "number_unit": False,
        "long": False,
        "hard": False,
    }


# ------------------------------------------------------------------------------------ data

have_prepared = (config.prepared_dir() / "us_train_dev.parquet").exists() and (
    config.prepared_dir() / "us_test_candidates.parquet"
).exists()
needs_prepared = pytest.mark.skipif(not have_prepared, reason="run `uv run esci data prepare`")


@pytest.mark.data
@needs_prepared
@pytest.mark.parametrize("split, n", [("dev", 4068), ("test", 8956)])
def test_slice_table(split, n):
    pl = pytest.importorskip("polars")
    table = text.slice_table(split)
    assert table.height == n and table["query_id"].n_unique() == n
    flags = list(text.SLICES)
    assert table.select(pl.sum_horizontal(pl.col(flags).null_count())).item() == 0
    either = table["negation"] | table["number_unit"] | table["long"]
    assert (table["hard"] == either).all()
    assert (table["negation"] == (table["negated_terms"].list.len() > 0)).all()


def _fresh_cache() -> bool:
    try:
        return have_prepared and text.catalog_cache_status()["fresh"]
    except OSError:  # no prepared products file
        return False


needs_fresh_cache = pytest.mark.skipif(
    not _fresh_cache(), reason="no fresh cleaned catalog: run `uv run esci text cache`"
)


@pytest.mark.data
@pytest.mark.skipif(
    not (config.prepared_dir() / "us_products.parquet").exists(), reason="no prepared catalog"
)
def test_catalog_cache_on_disk_is_fresh():
    # The one test that fails on a stale cache; the others that need it skip instead.
    status = text.catalog_cache_status()
    assert status["fresh"], status["reason"]


@pytest.mark.data
@needs_fresh_cache
def test_catalog_cache_matches_the_cleaner_and_bulk_matches_scalar():
    pl = pytest.importorskip("polars")
    cached = text.product_frame().head(3000)
    raw = (
        pl.scan_parquet(config.prepared_dir() / "us_products.parquet")
        .select("product_id", *text.PRODUCT_FIELDS.values())
        .head(3000)
        .collect()
    )
    assert cached["product_id"].to_list() == raw["product_id"].to_list()
    for name, column in text.PRODUCT_FIELDS.items():
        clean = text.clean_bullets if name == "bullets" else text.clean_field
        assert cached[name].to_list() == [clean(v) for v in raw[column].to_list()], name
    rows = cached.to_dicts()
    for template in text.TEMPLATES:
        assert text.doc_texts(cached, template).to_list() == [
            text.doc_text(r, template) for r in rows
        ]


def _without_volatile(d):
    """A report without its timestamps and timings, which differ on every run."""
    if isinstance(d, dict):
        return {
            k: _without_volatile(v) for k, v in d.items() if k not in ("generated_utc", "timing")
        }
    return d


@pytest.mark.data
@needs_prepared
def test_committed_slices_json_reproduces_from_the_code():
    # results/slices.json is the week-2 slice deliverable and the source of every slice number
    # in the docs. Recompute it; the negation metric needs the cleaned catalog.
    committed = json.loads((config.results_dir() / "slices.json").read_text(encoding="utf-8"))
    fresh = _fresh_cache()
    now = text.slices_report(negation_metric=fresh)
    if not fresh:
        for key in ("negation_metric", "negation_metric_ablation"):
            committed.pop(key)
    assert _without_volatile(now) == _without_volatile(committed)
