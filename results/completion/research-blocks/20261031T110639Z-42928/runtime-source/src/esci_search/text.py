"""One text layer for product fields and queries, shared by training and serving.

Agent-written (2026-10-28). The rungs this project trains and serves (L5-L7) read a product
through doc_text(), and every lexical scorer (L1, the LTR lexical features) reads text through
tokenize(), so the strings a model trains on are the strings it is served, byte for byte. The
anchor reproductions bypass it on purpose: L2 (zeroshot.py) and L4 (finetune_l4.py) read the
raw product_title, because they reproduce published numbers.

The query half (negation, number/unit, length) defines the dev slices and the plan's
hard-segment trigger. The trigger is a pure function of the query text, so both arms of any
comparison compute it identically. See docs/study/text.md for the derivations and traps.
"""

from __future__ import annotations

import functools
import hashlib
import html
import html.entities
import json
import math
import numbers
import operator
import re
import sys
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from esci_search import config


def _words(s: str) -> frozenset[str]:
    """A word list written as one whitespace-separated string, so long lists stay readable."""
    return frozenset(s.split())


# ------------------------------------------------------------------------------ field cleaning

# Tags whose rendering is a line break. Every other known tag renders inline, so it is removed
# without a space, as a browser would show it ("<b>Size</b>:" stays "Size:").
_BLOCK_TAGS = _words(
    """address article aside blockquote body br caption center dd div dl dt figcaption figure
    footer form h1 h2 h3 h4 h5 h6 head header hr html iframe img li main nav ol p pre section
    table tbody td tfoot th thead title tr ul"""
)
_INLINE_TAGS = _words(
    """a abbr b big cite code del em font i ins kbd label link mark meta nobr o:p q s small span
    strike strong sub sup tt u var wbr"""
)
# A tag is stripped only if its name is known AND it is either bare (<br>, </ b>, <br/>) or has
# name=value attributes (<p style="...">). That keeps literal angle-bracket text in titles,
# such as "<Revival Ver.>" or "<I Love You>", which a blanket <[^>]+> would delete.
_TAG = re.compile(
    r"<\s*/?\s*([a-z][a-z0-9]*(?::[a-z]+)?)(?:\s*/?\s*|\s+[\w:-]+\s*=[^<>]*)>", re.IGNORECASE
)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_SCRIPT = re.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>", re.DOTALL | re.IGNORECASE)
# Zero-width characters, soft hyphens, bidirectional marks and C0 controls that are not
# whitespace. NFKC keeps them all, and the tokenizer would cut a word at each ("Sam<LRM>sung").
_INVISIBLE = re.compile(
    "[\x00-\x08\x0e-\x1b\x7f\xad\N{ARABIC LETTER MARK}\N{ZERO WIDTH SPACE}-\N{RIGHT-TO-LEFT MARK}"
    "\N{LEFT-TO-RIGHT EMBEDDING}-\N{RIGHT-TO-LEFT OVERRIDE}\N{WORD JOINER}"
    "\N{LEFT-TO-RIGHT ISOLATE}-\N{POP DIRECTIONAL ISOLATE}\N{ZERO WIDTH NO-BREAK SPACE}]"
)
# C1 controls. In ESCI they are cp1252 bytes read as Latin-1 ("Men\x92s", "13.3\x94 Laptop",
# "1971\x961982"), so each is mapped back through cp1252; the five bytes cp1252 leaves undefined
# are deleted.
_C1 = re.compile("[\x80-\x9f]")
# A character reference: numeric, or '&' and a run of letters and digits that is an entity name
# or starts with a legacy one ("&nbspSize", "&plusmn3dB"). The same runs html.unescape reads.
_ENTITY = re.compile(r"&(?:#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[A-Za-z][A-Za-z0-9]*;?)")
# Legacy entities (HTML 4 names, valid without ';') that may run into a following letter: no
# English word starts with them. So "&nbspSize" is a space and "appliqu&eacutes" an accent,
# while "5G&LTE", "rock&notes" and "&microphone" stay text (html.unescape gives "5G<E").
_GLUED_ENTITIES = re.compile(
    r"nbsp|[A-Za-z](?:acute|grave|circ|tilde|uml|ring|cedil|slash)|AElig|aelig|szlig"
)
# Each pass peels one level of escaping, and a US title escapes '&' nine times over
# ("&amp;amp;amp;..."). The cap only guards against a cycle: reaching it raises.
_MAX_PASSES = 1000


def _cp1252(m: re.Match) -> str:
    return bytes([ord(m.group(0))]).decode("cp1252", errors="ignore")


def _missing(x) -> bool:
    """None, or any real NaN: Python's, numpy's (np.float32 is not a float) or pandas'."""
    if x is None:
        return True
    return isinstance(x, numbers.Real) and not isinstance(x, numbers.Integral) and math.isnan(x)


def _replace_tag(m: re.Match) -> str:
    name = m.group(1).lower()
    if name in _BLOCK_TAGS:
        return "\n"
    if name in _INLINE_TAGS:
        return ""
    return m.group(0)


def _strip_tags(s: str) -> str:
    if "<!--" in s:
        s = _COMMENT.sub(" ", s)
    s = _SCRIPT.sub("\n", s)
    return _TAG.sub(_replace_tag, s)


def _decode_entity(m: re.Match) -> str:
    ref = m.group(0)
    if ref[1] == "#" or ref[1:] in html.entities.html5:  # numeric, or a whole entity name
        return html.unescape(ref)
    name = ref[1:].rstrip(";")
    for end in range(len(name) - 1, 1, -1):  # the longest legacy entity the run starts with
        legacy = name[:end]
        if legacy in html.entities.html5:
            if name[end].isalpha() and not _GLUED_ENTITIES.fullmatch(legacy):
                break  # "&LTE", "&degree;": a word that starts like an entity
            return html.entities.html5[legacy] + ref[1 + end :]
    return ref


def _decode_entities(s: str) -> str:
    """html.unescape(), except that a legacy entity without ';' that runs into a word stays text
    unless it is &nbsp or an accented letter (_GLUED_ENTITIES)."""
    return _ENTITY.sub(_decode_entity, s)


def _step(steps: set[str] | None, name: str, before: str, after: str) -> str:
    if steps is not None and after != before:
        steps.add(name)
    return after


def _clean_text(x, steps: set[str] | None = None) -> str:
    """clean_field() before whitespace is collapsed, so bullets keep their line structure.

    `steps`, if given, collects the names of the steps that changed the text (catalog_facts()).
    """
    if _missing(x):
        return ""
    s = str(x)
    # Each step can make work for another: unescaping reveals tags ("&lt;p&gt;"), NFKC makes '<'
    # and '&' from full-width forms, and deleting an invisible character joins "<​b>" into a
    # tag or "&\xadamp;" into an entity. So repeat them all until the text stops changing.
    for _ in range(_MAX_PASSES):
        before = s
        s = _step(steps, "invisible", s, _INVISIBLE.sub("", s))
        if not s.isascii():
            s = _step(steps, "c1", s, _C1.sub(_cp1252, s))
        if "&" in s:
            s = _step(steps, "entities", s, _decode_entities(s))
        if "<" in s:
            s = _step(steps, "tags", s, _strip_tags(s))
        if not s.isascii():
            s = _step(steps, "nfkc", s, unicodedata.normalize("NFKC", s))
        if s == before:
            return s
    raise ValueError(f"cleaning found no fixpoint in {_MAX_PASSES} passes: {str(x)[:120]!r}")


def clean_field(x) -> str:
    """A product field or query as plain text.

    None and NaN become "". Invisible characters (zero-width, soft hyphens, bidi marks, C0
    controls) are deleted, C1 controls mapped back through cp1252, HTML entities decoded, known
    HTML tags removed and NFKC applied, repeatedly until nothing changes; then whitespace is
    collapsed to single spaces. The result is a fixpoint: clean_field(clean_field(x)) ==
    clean_field(x). Apply it at catalog build; the query helpers and tokenize() apply it again,
    which costs one pass on clean text.
    """
    return " ".join(_clean_text(x).split())


_CLOSERS = (".", "!", "?", ":", ";", ",")  # a segment ending in one of these gets no extra '.'


def _closed(s: str) -> str:
    return s if s.endswith(_CLOSERS) else s + "."


def clean_bullets(x) -> str:
    """Bullet points as sentences.

    ESCI stores bullets as newline-separated lines, usually without final punctuation, so a
    plain whitespace collapse would run them together. Each line is cleaned, empty lines are
    dropped, and a line without closing punctuation gets a period.
    """
    lines = (" ".join(line.split()) for line in _clean_text(x).splitlines())
    return " ".join(_closed(line) for line in lines if line)


# Cleaned column -> column in prepared/us_products.parquet.
PRODUCT_FIELDS = {
    "title": "product_title",
    "brand": "product_brand",
    "color": "product_color",
    "bullets": "product_bullet_point",
    "description": "product_description",
}
# Bump when clean_field or clean_bullets changes. product_frame() also keys its cache on a hash
# of the cleaning code (cleaning_fingerprint()), so a forgotten bump still rebuilds it. Anything
# built from cleaned text (bm25s indexes, embeddings, feature tables) must record
# catalog_cache_status()["key"] and be rebuilt when it changes.
CLEAN_VERSION = "3"


def products_clean_path() -> Path:
    return config.artifacts_dir() / "catalog" / "products_clean.parquet"


@functools.cache
def cleaning_fingerprint() -> str:
    """A hash of the cleaning code, its constants, and the Unicode and entity tables it reads."""
    import inspect

    functions = (
        _cp1252, _missing, _replace_tag, _strip_tags, _decode_entity, _decode_entities, _step,
        _clean_text, clean_field, _closed, clean_bullets,
    )  # fmt: skip
    patterns = (_TAG, _COMMENT, _SCRIPT, _INVISIBLE, _C1, _ENTITY, _GLUED_ENTITIES)
    parts = [
        CLEAN_VERSION,
        unicodedata.unidata_version,
        json.dumps(html.entities.html5, sort_keys=True),
        " ".join(sorted(_BLOCK_TAGS)),
        " ".join(sorted(_INLINE_TAGS)),
        repr((_CLOSERS, _MAX_PASSES)),
        *(r.pattern for r in patterns),
        *(inspect.getsource(f) for f in functions),
    ]
    return hashlib.sha256("\n\x00".join(parts).encode()).hexdigest()


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@functools.lru_cache(maxsize=8)
def _sha256_unchanged(path: str, size: int, mtime_ns: int) -> str:
    return _sha256_file(Path(path))


def _source_sha256(path: Path) -> str:
    """sha256 of a file, hashed again only when its size or mtime changes (the source is 466 MB,
    0.3 s). A file modified in the last few seconds is always rehashed: a same-size rewrite
    inside one clock tick can keep its mtime."""
    st = path.stat()
    if time.time() - st.st_mtime < 5:
        return _sha256_file(path)
    return _sha256_unchanged(str(path), st.st_size, st.st_mtime_ns)


def _write_atomically(path: Path, write: Callable[[Path], object]) -> None:
    """write(tmp) to a .part file, then rename it over `path`: a killed run leaves no torn file."""
    tmp = path.with_name(path.name + ".part")
    write(tmp)
    tmp.replace(path)


def catalog_cache_status() -> dict:
    """Whether products_clean.parquet matches the source and the cleaning code, without building.

    Returns {"fresh": bool, "reason": str, "key": the sidecar key a fresh cache carries, "built":
    the sidecar on disk or None}. Read-only, so any process may call it.
    """
    path = products_clean_path()
    source = config.prepared_dir() / "us_products.parquet"
    key = {"source_sha256": _source_sha256(source), "cleaning_sha256": cleaning_fingerprint()}
    if not path.exists():
        return {"fresh": False, "reason": f"{path} does not exist", "key": key, "built": None}
    try:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):  # missing, or cut short by a killed build
        return {
            "fresh": False,
            "reason": "sidecar missing or unreadable",
            "key": key,
            "built": None,
        }
    stale = [k for k, v in key.items() if meta.get(k) != v]
    reason = f"sidecar {', '.join(stale)} differ from the current ones" if stale else "fresh"
    return {"fresh": not stale, "reason": reason, "key": key, "built": meta}


def product_frame(rebuild: bool = False, columns: Iterable[str] | None = None, build: bool = False):
    """(product_id, title, brand, color, bullets, description), cleaned; "" where missing.

    Built from prepared/us_products.parquet and cached at
    ESCI_DATA/artifacts/catalog/products_clean.parquet. The sidecar JSON records the source's
    sha256 and cleaning_fingerprint(); a mismatch, or a sidecar that is missing or unreadable,
    makes the cache stale. Both files are written through a .part file and a rename.

    columns: read only these (product_id comes first). A missing or stale cache raises unless
    build=True (build if stale) or rebuild=True (build anyway): only the orchestrated
    `uv run esci text cache` should replace a 450 MB file that other processes may be reading,
    never the first reader that happens to notice. A build announces itself on stderr.
    """
    import polars as pl

    path = products_clean_path()
    sidecar = path.with_suffix(".json")
    source = config.prepared_dir() / "us_products.parquet"
    wanted = ["product_id", *(c for c in (columns or PRODUCT_FIELDS) if c != "product_id")]
    status = catalog_cache_status()
    if not rebuild and status["fresh"]:
        return pl.read_parquet(path, columns=wanted)
    reason = "rebuild requested" if rebuild else status["reason"]
    if not (build or rebuild):
        raise RuntimeError(
            f"the cleaned catalog cache is stale ({reason}): `uv run esci text cache`"
        )
    print(f"text: building {path.name} ({reason}); about a minute", file=sys.stderr, flush=True)
    key = status["key"]

    started = time.perf_counter()
    raw = pl.scan_parquet(source).select("product_id", *PRODUCT_FIELDS.values()).collect()
    cleaned = {"product_id": raw["product_id"]}
    for name, column in PRODUCT_FIELDS.items():
        clean = clean_bullets if name == "bullets" else clean_field
        cleaned[name] = pl.Series(name, [clean(v) for v in raw[column].to_list()], dtype=pl.String)
    frame = pl.DataFrame(cleaned)
    seconds = round(time.perf_counter() - started, 1)

    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomically(path, lambda tmp: frame.write_parquet(tmp, compression="zstd"))
    meta = {
        "clean_version": CLEAN_VERSION,
        **key,
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "rows": frame.height,
        "bytes": path.stat().st_size,
        "empty_after_cleaning": {c: int((frame[c] == "").sum()) for c in PRODUCT_FIELDS},
        "build_seconds": seconds,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    text = json.dumps(meta, indent=2)
    _write_atomically(sidecar, lambda tmp: tmp.write_text(text, encoding="utf-8"))
    return frame.select(wanted)


# ------------------------------------------------------------------------------ doc templates

# Field order per template. "tbc" is the cross-encoder default (plan 2.4); "tbcb" and "tbcd"
# are the input-length ablation (plan 2.6, ablation 4).
TEMPLATES: dict[str, tuple[str, ...]] = {
    "t": ("title",),
    "tbc": ("title", "brand", "color"),
    "tbcb": ("title", "brand", "color", "bullets"),
    "tbcd": ("title", "brand", "color", "description"),
}
DEFAULT_TEMPLATE = "tbc"
_LABELS = {
    "title": "",
    "brand": "Brand: ",
    "color": "Color: ",
    "bullets": "Bullets: ",
    "description": "Description: ",
}


def doc_text(
    fields: Mapping[str, str | None], template: str = DEFAULT_TEMPLATE, labels: bool = True
) -> str:
    """The canonical product string, e.g. "Title. Brand: X. Color: Y."

    `fields` holds cleaned values (product_frame() columns) and must have a key for every field
    of the template, None or "" when empty. A missing key raises KeyError, as a missing column
    does in doc_text_expr(), so a mapping keyed "product_brand" fails instead of dropping the
    brand. Empty fields are skipped whole, label included, and a segment that already ends in
    punctuation gets no extra period. labels=False drops the "Brand: " labels and keeps the
    periods: the text for lexical indexes, where the label words would otherwise be terms of
    most documents. doc_text_expr() is the bulk version and agrees with this byte for byte.
    """
    parts = []
    for name in TEMPLATES[template]:
        if name not in fields:
            raise KeyError(
                f"doc_text: field {name!r} is missing; template {template!r} needs "
                f"{', '.join(TEMPLATES[template])} (None when empty)"
            )
        value = fields[name] or ""
        if value:
            parts.append(_closed((_LABELS[name] if labels else "") + value))
    return " ".join(parts)


def doc_text_expr(template: str = DEFAULT_TEMPLATE, labels: bool = True):
    """doc_text() as a polars expression over product_frame() columns, aliased "text"."""
    import polars as pl

    segments = []
    for name in TEMPLATES[template]:
        value = pl.col(name).fill_null("")
        segment = pl.concat_str([pl.lit(_LABELS[name] if labels else ""), value])
        closed = functools.reduce(operator.or_, [value.str.ends_with(c) for c in _CLOSERS])
        segment = pl.when(closed).then(segment).otherwise(pl.concat_str([segment, pl.lit(".")]))
        segments.append(pl.when(value != "").then(segment))  # null when empty, then skipped
    return pl.concat_str(segments, separator=" ", ignore_nulls=True).alias("text")


def doc_texts(frame, template: str = DEFAULT_TEMPLATE, labels: bool = True):
    """doc_text() for every row of a frame with product_frame() columns, as a String Series."""
    return frame.select(doc_text_expr(template, labels)).to_series()


# ---------------------------------------------------------------------------- lexical tokens

# bm25s.stopwords.STOPWORDS_EN (bm25s 0.3.15; the 33-word Lucene English set). Copied so that
# importing this module does not import bm25s; tests/test_text.py pins the copy. It drops
# "no", "not" and "with" but keeps "without", so the lexical layer is blind to most negation by
# design: negation is handled by negations() below.
STOPWORDS = _words(
    """a an and are as at be but by for if in into is it no not of on or such that the their then
    there these they this to was will with"""
)
# Unicode letters and digits; unlike bm25s's default \w\w+, it keeps 1-character tokens,
# because "2 pack", "size 6", "vitamin d" and "usb c" carry meaning in product search.
TOKEN_PATTERN = r"[^\W_]+"
_TOKEN = re.compile(TOKEN_PATTERN)

# The Combining Diacritical Marks block (U+0300-U+036F): Latin, Greek and Cyrillic accents.
_ACCENTS = re.compile("[\N{COMBINING GRAVE ACCENT}-\N{COMBINING LATIN SMALL LETTER X}]")
# w/o, w/ o, w/out, w/ out, but not "w/ o-ring", "w/ o rings" or "w/o-rings": with an O-ring.
_W_OUT = re.compile(r"\bw/(?:o\b(?!-rings?\b)|\s?out\b|\so\b(?![\s-]?rings?\b))")
_W_SLASH = re.compile(r"\bw/")  # w/ lid, w/lid
# 55" -> 55 inch. Also two single quotes (8'', 16’’, 12‘’) and a left double quote glued to the
# number (15“), which sellers use as inch marks; a lone ’ after a number is feet.
_INCH_MARK = re.compile(r"(?<=\d)(?:\s*(?:\"|”|″|′′|''|’’|‘’)|“)")
_FEET_INCHES = re.compile(r"(?<=\d)['’′](?=\d)")  # 5'5" -> 5 ft 5 inch, not the number 55
# 6' -> 6 ft, but 90's stays a word. A mark before "x" and a number, or before a dimension
# letter, is feet too: 10'x10' reads like 10' x 10', and 8'L x 4'W like 8' L x 4' W.
_FOOT_MARK = re.compile(r"(?<=\d)\s*['’′](?:(?![^\W_])|(?=x\s*\d|[lwhd](?![^\W_])))")
_APOSTROPHE = re.compile(r"(?<=[^\W_])['’ʼ‘](?=[^\W_])")  # men's -> mens, don't -> dont
_LETTER_DIGIT = re.compile(r"(?<=[^\W\d_])(?=\d)|(?<=\d)(?=[^\W\d_])")  # 32oz -> 32 oz
# Spellings of a unit after a number, mapped to one ("5 lbs" = "5 pounds" = "5lb" -> "5 lb").
# "ct" stands for both count and carat, so "100 count" meets "100 ct" and "1 carat" meets
# "1 ct" (jewelry). "gm" is left alone: after a number it is often General Motors ("99-07 GM").
_UNIT_SYNONYMS = {
    "inches": "inch", "in": "inch", "feet": "ft", "foot": "ft",
    "yard": "yd", "yards": "yd", "yds": "yd",
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
    "ounce": "oz", "ounces": "oz", "pound": "lb", "pounds": "lb", "lbs": "lb",
    "gram": "g", "grams": "g", "kilogram": "kg", "kilograms": "kg", "kilo": "kg", "kilos": "kg",
    "kgs": "kg", "milligram": "mg", "milligrams": "mg", "microgram": "mcg", "micrograms": "mcg",
    "gallon": "gal", "gallons": "gal", "quart": "qt", "quarts": "qt",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l", "ltr": "l", "ltrs": "l",
    "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
    "cubic": "cu",
    "gig": "gb", "gigs": "gb", "gigabyte": "gb", "gigabytes": "gb",
    "terabyte": "tb", "terabytes": "tb",
    "packs": "pack", "pk": "pack", "pks": "pack",
    "count": "ct", "counts": "ct", "carat": "ct", "carats": "ct", "ctw": "ct",
    "pcs": "pc", "piece": "pc", "pieces": "pc",
    "volt": "v", "volts": "v", "watt": "w", "watts": "w", "horsepower": "hp",
}  # fmt: skip
_NUMBER_WORDS = r"(?:one|two|three|four|five|six|seven|eight|nine|ten)\b"
# A unit word right after a number, or after a number and a hyphen (60-feet). "in" only when no
# number follows, so "2 in 1", "2-in-1" and "3 in one" survive.
_UNIT = re.compile(
    r"(?<=\d[ -])(?:"
    + "|".join(sorted((u for u in _UNIT_SYNONYMS if u != "in"), key=len, reverse=True))
    + rf"|in(?![ -](?:\d|{_NUMBER_WORDS})))(?![^\W_])"
)


def _fold(s: str) -> str:
    """NFKC, lowercase, and strip Latin diacritics, so "Pokémon" and "pokemon" meet."""
    s = unicodedata.normalize("NFKC", s).lower()
    if s.isascii():
        return s
    return unicodedata.normalize("NFC", _ACCENTS.sub("", unicodedata.normalize("NFKD", s)))


def lexical_normalize(text: str | None) -> str:
    """The text every lexical token is cut from.

    NFKC, lowercase, Latin diacritics stripped, w/o -> without, w/ -> with, inch and foot marks
    after a number spelled out (5'5" -> 5 ft 5 inch), apostrophes inside words dropped, letters
    and digits split apart (32oz -> 32 oz), and unit words after a number mapped to one spelling
    (5 lbs -> 5 lb, 100 grams -> 100 g). Punctuation is kept: the negation parser reads it as a
    boundary.
    """
    if not text:
        return ""
    s = text.lower() if text.isascii() else _fold(text)
    if "w/" in s:
        s = _W_SLASH.sub("with ", _W_OUT.sub(" without ", s))
    s = _INCH_MARK.sub(" inch ", s)
    s = _FEET_INCHES.sub(" ft ", s)
    s = _FOOT_MARK.sub(" ft ", s)
    s = _APOSTROPHE.sub("", s)
    s = " ".join(_LETTER_DIGIT.sub(" ", s).split())
    return _UNIT.sub(lambda m: _UNIT_SYNONYMS[m.group(0)], s)


@functools.cache
def _stemmer():
    import Stemmer  # PyStemmer: Snowball English (Porter2), C speed

    return Stemmer.Stemmer("english")


@functools.lru_cache(maxsize=1 << 18)
def stem(word: str) -> str:
    """Snowball English stem of one lowercase word."""
    return _stemmer().stemWord(word)


def tokenize(text: str | None) -> list[str]:
    """Lexical tokens: clean_field(), lexical_normalize(), alphanumeric runs, stopwords dropped,
    then stems.

    Raw queries carry entities and invisible characters ("&#34;bed swing&#34;"), so the text is
    cleaned first, as every query helper does; on catalog text that is already clean this is a
    no-op pass. The order (stopwords removed before stemming) is bm25s.tokenize's, so
    bm25s.tokenize([lexical_normalize(clean_field(t))], token_pattern=TOKEN_PATTERN,
    stopwords="en", stemmer=Stemmer.Stemmer("english")) returns the same tokens.
    """
    normalized = lexical_normalize(clean_field(text))
    return [stem(w) for w in _TOKEN.findall(normalized) if w not in STOPWORDS]


def tokenize_many(texts: Iterable[str | None]) -> list[list[str]]:
    """tokenize() over many texts, with one stem cache for the whole batch."""
    stem_word = _stemmer().stemWord
    cache: dict[str, str] = {}
    out = []
    for text in texts:
        tokens = []
        for w in _TOKEN.findall(lexical_normalize(clean_field(text))):
            if w in STOPWORDS:
                continue
            s = cache.get(w)
            if s is None:
                s = cache[w] = stem_word(w)
            tokens.append(s)
        out.append(tokens)
    return out


# ----------------------------------------------------------------------- query understanding

# Word lists for the negation parser. Version 1 was written on train query text and frozen
# before dev was read. Every change since then was triggered by dev queries, judged dev pairs,
# catalog text or a reviewer's synthetic case, so the rules are now tuned on dev too:
# docs/study/text.md (5.3) lists each change with the query that triggered it.
_ARTICLES = _words("a an the any some")
_PRONOUNS = _words(
    """i me my mine myself you your yours yourself he him his she her hers it itself we us our ours
    they them their theirs this that these those who whom whose what which one something
    anything nothing everything someone anyone everyone"""
)
# Auxiliaries and contractions after apostrophe removal ("i'm" -> "im"). "X is not Y" is a
# sentence (a book title, a slogan), not a product constraint.
_AUX = _words(
    """is are was were be been being am do does did has have had can could will would shall should
    may might must shalt im ive youre youve hes shes its theyre weve thats whats dont doesnt
    didnt isnt arent wasnt werent cant couldnt wont wouldnt shouldnt gonna wanna gotta lets"""
)
_PREPOSITIONS = _words(
    """for with in on at by from to into onto of under over above below between about after before
    during through than like as per via near inside outside within off up down out upon toward
    towards against around behind beyond across along"""
)
_CONJUNCTIONS = _words("and or nor but so because if when while where whether then than")
# Words after "not" that make it a degree or time phrase, not an exclusion: "not too long",
# "not today", "not only", "not sure".
_DEGREE = _words(
    """so too very really entirely exactly quite just only even ever always never necessarily much
    more most less least enough all yet again anymore longer today tonight now here there
    forever sure until till rather likely made essential important"""
)
# Quantity and size words end a scope too: "syringe without needle qty 1" and "bed frame
# without headboard queen" exclude the needle and the headboard only. ("full" is left out: it
# is too often an adjective. So is singular "piece", which ends compound nouns: "face shield
# without nose piece" excludes the nose piece, not the nose.)
_MEASURE = _words(
    """qty quantity pack packs count pc pcs pieces set sets size sizes inch ft oz lb gal qt ml mm
    cm gb tb twin queen king"""
)
# Words before "not" that make it sentential: "art of not giving", "but not stirred",
# "can't believe it's not butter", "definitely not paid".
_NOT_AFTER = _words(
    """of but or why how if whether please believe think know definitely literally probably
    absolutely certainly maybe really just still never simply actually obviously clearly surely"""
)
# Who a product is for. They end a negation scope: "shoes no laces men" excludes laces only.
_AUDIENCE = _words(
    """men mens man women womens woman ladies lady kids kid boys boy girls girl baby babies toddler
    toddlers adult adults teen teens unisex infant infants youth junior juniors child children"""
)
# Participles that end a scope: "no salt added", "bulbs not included", "no tools required".
_POSTPOSED = _words("added included required needed necessary attached allowed")
# Text-carrying merchandise. A "not"/"except" (or a leading "no") in such a query is almost
# always a quoted slogan or title: "straight not narrow shirt", "mask not required sign",
# "george not found hoodie", "'love not perfect inspirational family' canvas".
_MERCH = _words(
    """shirt shirts tshirt tshirts tee tees hoodie hoodies sweatshirt sweatshirts hat hats cap caps
    sticker stickers decal decals sign signs poster posters canvas book books novel novels kindle
    paperback hardcover hardback audiobook ebook dvd bluray cd vinyl album song songs mug mugs
    tumbler tumblers flag flags banner banners"""
)
# Words before "no" that make it a sentence: "hate has no home here", "there is no planet b",
# "i have no idea". The auxiliaries and pronouns of _sentential_not(), minus the nouns "can"
# ("trash can no lid") and "one" ("all in one no drill shelf").
_NO_AFTER = (_AUX | _PRONOUNS) - {"can", "one"}
# Colour, size and price words. After a singular negated noun they are the shopper's other
# constraints, not part of the excluded thing: "mug without lid black" excludes the lid.
_ATTRIBUTES = _words(
    """black white red blue green yellow orange purple pink brown grey gray silver gold beige navy
    tan teal maroon ivory cream clear transparent turquoise burgundy khaki charcoal small large
    medium big little mini tiny huge giant jumbo xs xl xxl cheap cheaper cheapest inexpensive
    affordable budget"""
)
# "no X" where X makes a name, not an exclusion: "no show socks", "No Fear", "no man's sky".
_NO_TRAPS = _words(
    "show fear nonsense man mans brainer doubt problem problems way matter worries one place"
)
_INTERJECTIONS = _words("oh yeah yes say said")
# "X free" where the phrase is not "without X": "hands free", "tax free", "books free"
# (free of charge), "stress free" (an experience, not an ingredient).
_FREE_TRAPS = _words(
    """hands hand tax duty toll scot care carefree worry hassle stress trouble risk fuss feel set
    break born home all be get download downloads app apps book books ebook ebooks kindle novel
    novels cookbook cookbooks romance game games movie movies music song songs audiobook
    audiobooks shipping item items stuff prime online completely totally"""
)
# "free Y" where "free" modifies Y, so the word before it is not negated: "free shipping",
# "free standing", "hair free part", "kms free shape".
_FREE_COMPOUNDS = _words(
    """shipping delivery returns return gift gifts sample samples trial part standing stand range
    weight weights style size shape people spirit fire guy form fall flow floating motion throw
    throws kick agent will speech time download downloads app apps ebook ebooks kindle book
    books movie movies music games game stuff item items prime tress fly country"""
)
# Prefix cues; "free" is the suffix cue ("gluten free", "sugar-free") and "free of" a prefix.
_PREFIX_CUES = _words("without no not non except excluding minus sans")
_CUES = _PREFIX_CUES | {"free"}
# Two-word prefix cues as (word, the word before it): "free of", "free from", "except for".
_TWO_WORD_CUES = frozenset(
    {("of", "free"), ("from", "free"), ("for", "except"), ("for", "excluding")}
)
_COORD = frozenset({"and", "or", "nor"})
_FUNCTION = STOPWORDS | _ARTICLES | _PRONOUNS | _AUX | _PREPOSITIONS | _CONJUNCTIONS | _CUES
# Function words that are not negation cues: the long rule's "phrased query" test.
PHRASING_WORDS = _FUNCTION - _CUES
# Never negatable: function, degree, audience, participle and quantity words.
_NOT_CONTENT = _FUNCTION | _DEGREE | _AUDIENCE | _POSTPOSED | _MEASURE
# In a document, a negation cue's reach stops at these ("no lid, with handle").
_CLAUSE_BREAKS = (_PREPOSITIONS - {"of"}) | {"but"}
# What may stand between X and "not included" / "sold separately" in a document.
_LINKS = frozenset({"is", "are", "was", "were", "(", "-", "–", "—", ":", ","})
# Words, plus the punctuation that ends a negation scope. '&' reads as "and", '/' as "or".
_PARSE_TOKEN = re.compile(r"[^\W_]+|[&/,;:()\[\]{}|!?\"“”+]|(?<!\S)[-–—](?!\S)|\.(?!\S)")
_PUNCT_WORDS = {"&": "and", "/": "or"}
# doc_text()'s field labels, as parse tokens: "brand" in "... Brand: Acme." is the template's.
_LABEL_WORDS = frozenset(label[:-2].lower() for label in _LABELS.values() if label)
_SEGMENT_ENDS = frozenset(_CLOSERS)


@dataclass(frozen=True)
class Negation:
    """One negated phrase: the cue that fired and the content words it excludes."""

    cue: str
    terms: tuple[str, ...]


def _parse_tokens(text: str | None) -> list[str]:
    return [
        _PUNCT_WORDS.get(t, t) for t in _PARSE_TOKEN.findall(lexical_normalize(clean_field(text)))
    ]


def _is_content(tok: str) -> bool:
    """A word that can be negated: not punctuation, a number or one of _NOT_CONTENT."""
    return tok[:1].isalnum() and not tok[0].isdigit() and tok not in _NOT_CONTENT


def _scope(toks: list[str], start: int, cue: str, max_len: int) -> list[Negation]:
    """The content words a prefix cue governs, one Negation per coordinated phrase.

    A phrase ends at punctuation, a number, a function word, an audience word or another cue.
    "without nuts or seeds" gives two phrases. More than max_len content words in a row means
    the cue phrase is a premodifier ("no heat fireplace insert"), so only the first word is
    negated.
    """
    phrases: list[list[tuple[str, ...]]] = []  # each phrase is a list of word units
    current: list[tuple[str, ...]] = []
    j = start
    while j < len(toks):
        tok = toks[j]
        if not current and tok in _ARTICLES:  # "without the shell", "without any sugar"
            j += 1
            continue
        if not current and not phrases and tok in _PRONOUNS:  # "without you", "not my idea"
            return []
        if tok in _COORD and current:  # "without nuts or seeds"
            phrases.append(current)
            current = []
            j += 1
            continue
        if current[-1:] == [("vitamin",)] and len(tok) == 1 and tok.isalpha():
            current[-1] = ("vitamin", tok)  # "without vitamin a": the letter is a name
            j += 1
            continue
        if not _is_content(tok):
            break
        current.append((tok,))
        if len(current) > max_len:
            break
        j += 1
    if current:
        phrases.append(current)
    return [Negation(cue, tuple(w for unit in _head(p, max_len) for w in unit)) for p in phrases]


def _head(phrase: list[tuple[str, ...]], max_len: int) -> list[tuple[str, ...]]:
    """Trim a phrase to what the cue negates.

    Too long means the cue phrase premodifies the product noun ("no heat fireplace insert").
    A plural first word is the head, because English premodifiers are singular ("pencil
    holder", never "pencils holder"), so "without wheels cheap" negates "wheels" only. A
    colour, size or price word after the first word is another constraint, not part of the
    excluded thing: "without lid purple" negates "lid", while "without white outline" keeps
    both words.
    """
    first = phrase[0]
    plural = (
        len(first) == 1
        and len(first[0]) > 3
        and first[0].endswith("s")
        and not first[0].endswith(("ss", "us", "is"))
    )
    trailing_attribute = len(phrase) == 2 and phrase[1] in {(a,) for a in _ATTRIBUTES}
    if len(phrase) > max_len or (len(phrase) > 1 and (plural or trailing_attribute)):
        return phrase[:1]
    return phrase


def _indifferent(toks: list[str], k: int) -> bool:
    """True when toks[k] is the "without" of "with or without" ("with/without", "with and
    without"): the shopper, or the product, takes either."""
    return toks[k] == "without" and k >= 2 and toks[k - 1] in _COORD and toks[k - 2] == "with"


def _sentential_not(toks: list[str], i: int) -> bool:
    """True when "not" negates a clause (a title, a slogan) rather than a product attribute."""
    prev = toks[i - 1] if i > 0 else ""
    nxt = toks[i + 1] if i + 1 < len(toks) else ""
    if i == 0:  # "not without my ghosts", "not until forever"
        return True
    # "is not", "i'm not", "art of not" ... except a relative clause: "phones that are not X".
    relative = prev in ("is", "are") and i >= 2 and toks[i - 2] in ("that", "which")
    if (prev in _AUX or prev in _PRONOUNS or prev in _NOT_AFTER) and not relative:
        return True
    if not nxt or nxt in _FUNCTION or nxt in _DEGREE or nxt[0].isdigit():
        return True
    return len(nxt) > 4 and nxt.endswith("ing")  # "not giving", "not happening"


def _names_merch(toks: list[str], skip: int) -> bool:
    """True if the query names merchandise anywhere except at the negated word's position."""
    return any(t in _MERCH for j, t in enumerate(toks) if j != skip)


def _prefix_negations(toks: list[str], i: int) -> list[Negation]:
    cue = toks[i]
    prev = toks[i - 1] if i > 0 else ""
    nxt = toks[i + 1] if i + 1 < len(toks) else ""
    if cue == "not" and nxt in _POSTPOSED:  # "bulbs not included" excludes the word before
        if _names_merch(toks, i - 1):  # "mask not required sign": the sign's text
            return []
        return [Negation(cue, (prev,))] if prev and _is_content(prev) else []
    # Merchandise named anywhere except as the negated word ("nail polish strips not stickers").
    merch = _names_merch(toks, i + 1)
    start, max_len = i + 1, 2
    if cue == "not":
        if merch or _sentential_not(toks, i):
            return []
        max_len = 1
    elif cue == "no":
        if not nxt or nxt[0].isdigit() or nxt in _NO_TRAPS or prev in _INTERJECTIONS:
            return []  # "no 2 pencil", "no show socks", "oh no"
        if prev in _NO_AFTER:  # "hate has no home here yard sign", "i have no idea mug"
            return []
        # "no heaven without you shirt". Only a leading "no": in "polo shirts for men no pocket"
        # (train) the shirt is the product and the pocket is excluded.
        if i == 0 and merch:
            return []
        # "no calorie snacks": "no X" premodifies the product noun, so one word. A participle
        # closing the phrase brackets it instead: "no box spring needed" negates both words.
        max_len = 2 if not _POSTPOSED.isdisjoint(toks[i + 2 : i + 4]) else 1
    elif cue == "non":
        if nxt[:1].isdigit():
            return []
        max_len = 1
    elif cue in ("except", "excluding", "minus"):
        if merch or nxt[:1].isdigit():  # "do not flush anything except toilet paper sign"
            return []
        if nxt == "for":  # "except for"
            start += 1
    elif _indifferent(toks, i):
        return []  # "gazebo with or without screen": the shopper does not mind either way
    return _scope(toks, start, cue, max_len)


def _free_negations(toks: list[str], i: int) -> list[Negation]:
    nxt = toks[i + 1] if i + 1 < len(toks) else ""
    if nxt in ("of", "from"):  # "free of gluten" reads like "without gluten"
        return _scope(toks, i + 2, "free", 2)
    if nxt in _FREE_COMPOUNDS or nxt == "for":  # "free shipping", "free for kindle"
        return []
    out = []
    k = i - 1  # walk back over "gluten, dairy and soy free" (or "gluten, dairy, and soy free")
    conjunction = False  # a comma joins only inside an "A, B and C" list, not "large, gluten free"
    while k >= 0 and _is_content(toks[k]) and toks[k] not in _FREE_TRAPS:
        out.append(Negation("free", (toks[k],)))
        if k < 2:
            break
        if toks[k - 1] in _COORD:
            conjunction = True
            if k >= 3 and toks[k - 2] == ",":  # the Oxford comma: ", and" is one separator
                k -= 1
        elif toks[k - 1] != "," or not conjunction:
            break
        k -= 2
    return out[::-1]


def negations(query: str | None) -> list[Negation]:
    """Every negated phrase in a query, in order, without duplicates.

    Cues: "without", "no", "not", "non", "except", "excluding", "minus", "sans", "free of" and
    the "X free" / "X-free" suffix. Sentences and slogans ("i'm not special", "proud not loud
    shirt"), names ("no show socks", "free people") and price senses ("kindle books free")
    return nothing: precision matters more than recall for a slice and a penalty feature.
    """
    toks = _parse_tokens(query)
    found: list[Negation] = []
    for i, tok in enumerate(toks):
        if tok == "free":
            found += _free_negations(toks, i)
        elif tok in _PREFIX_CUES:
            found += _prefix_negations(toks, i)
    return list(dict.fromkeys(found))


def negated_terms(query: str | None) -> list[str]:
    """The negated content words, one string per negated phrase, in query order.

    "energy bar without nuts" -> ["nuts"]; "gluten free bread" -> ["gluten"]; "dairy and
    gluten free" -> ["dairy", "gluten"]. A phrase the cue governs as a unit stays one string:
    "phone without answering machine" -> ["answering machine"], so that every returned term
    can be passed straight to mentions_term().
    """
    return list(dict.fromkeys(" ".join(n.terms) for n in negations(query)))


def _negated_positions(toks: list[str]) -> set[int]:
    """Positions of a document's tokens that sit inside a negation ("Nut-Free", "no added
    sugar", "batteries are not included", "bulbs sold separately"), so a product that says it
    lacks a thing is not counted as mentioning it. The cues and lists read as on the query side.
    """
    n = len(toks)
    marked: set[int] = set()
    for i, tok in enumerate(toks):
        if not _is_content(tok):
            continue
        # A cue up to four tokens back, in the same clause: "no artificial colors or flavors",
        # "free of gluten", "except for dolls". "non" is a one-word prefix, as in queries:
        # "Non-GMO Cashew Almond Blend" lists almonds. "with or without camera" offers both.
        for k in range(i - 1, max(-1, i - 5), -1):
            back = toks[k]
            if _indifferent(toks, k):
                break
            if (back in _PREFIX_CUES and (back != "non" or k == i - 1)) or (
                k > 0 and (back, toks[k - 1]) in _TWO_WORD_CUES
            ):
                marked.add(i)
                break
            if not back[:1].isalnum() or back in _CLAUSE_BREAKS:
                break
        # "X free", "X, Y and Z free", "X, Y, and Z free" (each conjunct one or two words), not
        # "X free shipping". As in _free_negations(), a comma joins only inside a list closed by
        # and/or: in "Mixed Nuts, Salted, Gluten-Free" only the gluten is absent.
        j, separator = i + 1, None
        while j < n:
            if toks[j] == "free":
                listed = separator is None or separator in _COORD
                if listed and (j + 1 >= n or toks[j + 1] not in _FREE_COMPOUNDS):
                    marked.add(i)
                break
            if toks[j] not in _COORD and toks[j] != ",":
                break
            if toks[j] == "," and j + 1 < n and toks[j + 1] in _COORD:
                j += 1  # the Oxford comma: ", and" is one separator
            separator = toks[j]
            j += 1
            words = 0
            while j < n and words < 2 and _is_content(toks[j]):
                j += 1
                words += 1
            if not words:
                break
        # "X not included", "X sold separately", also with a copula or punctuation between:
        # "Battery (Not Included)", "Batteries are not included", "Batteries - Not Included",
        # "Batteries: Not Included", "Lids are sold separately", "(Stand is NOT Included)".
        j = i + 1
        while j < n and toks[j] in _LINKS:
            j += 1
        if toks[j : j + 2] == ["sold", "separately"] or (
            j + 1 < n and toks[j] == "not" and toks[j + 1] in _POSTPOSED
        ):
            marked.add(i)
    return marked


def _label_positions(toks: list[str]) -> set[int]:
    """Positions of doc_text()'s field labels ("Brand:", "Color:"): template words, which every
    product with a brand or a color would otherwise "mention"."""
    return {
        p
        for p, t in enumerate(toks)
        if t in _LABEL_WORDS
        and toks[p + 1 : p + 2] == [":"]
        and (p == 0 or toks[p - 1] in _SEGMENT_ENDS)
    }


def mentions_term(doc_text: str | None, term: str) -> bool:
    """True if the document contains `term` outside a negation, comparing stems.

    "Mixed Nuts, 16 oz" mentions "nuts"; "Nut-Free Energy Bar" and "Bars (nuts not included)"
    do not. A multi-word term must appear as a contiguous run ("answering machine",
    "vitamin a"). doc_text()'s labels are not words of the product: "Brand: Acme" does not
    mention "brand". Stems are compared, so "Nuts" matches "nut", but "peanut" does not: the
    check is lexical, and docs/study/text.md lists what it misses.
    """
    wanted = [stem(w) for w in _TOKEN.findall(lexical_normalize(term))]
    if not wanted:
        return False
    toks = _parse_tokens(doc_text)
    blocked = _negated_positions(toks) | _label_positions(toks)
    words = [(stem(t), i in blocked) for i, t in enumerate(toks) if t[:1].isalnum()]
    k = len(wanted)
    for p in range(len(words) - k + 1):
        run = words[p : p + k]
        if all(s == w for (s, _), w in zip(run, wanted)) and not any(b for _, b in run):
            return True
    return False


def checkable_terms(query: str | None) -> list[str]:
    """negated_terms() minus those the query also uses outside the negation.

    In "guitar starter kit without guitar" or "cup holder for car without cup" every relevant
    product mentions the word, so a lexical check cannot tell a violation from a match.
    """
    return [t for t in negated_terms(query) if not mentions_term(query, t)]


def negation_violated(query: str | None, doc_text: str | None) -> bool:
    """True if the document mentions any checkable term the query negates.

    This is the negation slice's error: "share of queries whose top-1 product contains the
    negated term" (plan 2.5) is the mean of this over the top-1 products of the slice's queries
    that have a checkable term (slice_table()'s negation_checkable). A query without one can
    never violate, so it is left out of the denominator and reported separately. Compute the
    rate for a run with negation_violations(), which fixes that denominator.
    """
    return any(mentions_term(doc_text, term) for term in checkable_terms(query))


# A number followed by a unit, a dimension, a price, a size or an age. Bare numbers (model
# numbers such as "iphone 11" or "ps4") do not count: they name an entity, not a quantity.
_NUMBER = r"(?<![\w.])(?:\d+(?:[.,]\d+)?|\.\d+)(?:\s*/\s*\d+)?"
_LENGTHS = r"ft | feet | foot | in | inch(?:es)? | yds? | yards? | m | meters? | metres? | cm | mm"
# "tablets" only in the plural: "fire hd 10 tablet" is a device, "100 tablets" a pill count.
# "yard" not before "sign": "sweet 16 yard signs" are lawn signs.
_SPACED_UNITS = rf"""
    inch(?:es)? | in(?![\s-]*(?:\d|{_NUMBER_WORDS})) | ft | feet | foot | yds? | miles?
  | yards?(?!\s+signs?\b) | mm | cm | meters? | metres? | km | microns?
  | sq\.?\s*(?:{_LENGTHS}) | square\s+(?:f(?:ee|oo)t | inch(?:es)? | yards? | meters? | metres?)
  | fl\.?\s?oz | oz | ounces? | lbs? | pounds? | grams? | gsm | kgs? | kilos? | kilograms? | mg
  | mcg | tons? | tonnes? | carats? | ctw | kt
  | ml | liters? | litres? | ltrs? | gal | gallons? | qt | quarts? | pints? | cc | cups?
  | tsps? | tbsps? | tbs | teaspoons? | tablespoons?
  | cu\.?\s*(?:ft|in) | cubic\s+(?:f(?:ee|oo)?t|inch(?:es)?|yards?)
  | gb | tb | mb | gigs? | gigabytes? | terabytes?
  | volts? | watts? | kw | kwh | wh | amps? | mah | ah | hz | khz | mhz | ghz | hp | horsepower
  | mp | fps | dpi | psi | btu | rpm | cfm | gpm | mph | lumens? | lm
  | awg | gauge | ga | mils? | tpi
  | packs? | pk | count | ct | pcs | pc | pieces? | pairs? | sets? | sheets? | rolls?
  | capsules? | tablets | softgels? | gummies | servings?
  | years? | yrs? | months? | weeks? | days? | hours? | hrs? | minutes? | mins? | seconds? | secs?
  | degrees? | percent | dollars? | bucks | cents? | usd
"""
# Glued single letters: 4k, 1080p, 12v, 100w, 2l, 3t, 2x. Not "a": in train and dev queries a
# glued "a" is a model or a name more often than amps ("134a refrigerant", "mi 7a", "2a
# apparel"). Glued xl sizes take one digit (2xl-7xl); "63xl", "902xl", "pgi-280xl" are ink.
_NUMBER_UNIT = re.compile(
    rf"""
      {_NUMBER} [\s-]* (?: {_SPACED_UNITS} ) (?![^\W_])        # 10 ft, 32oz, 12-pack, 64gb
    | {_NUMBER} [kpvwltx] (?![^\W_])                             # glued: 4k 1080p 12v 3t 2x
    | (?<![\w.]) \d (?: xl | xxl | xxxl | xs ) (?![^\W_])         # 2xl, 3xl
    | (?<![\w.]) \d{{2,}} (?:\.\d+)? \s* g (?![^\W_])            # 100g, 500 g (not 4g/5g networks)
    | {_NUMBER} \s+ k (?=\s+[^\W\d_])                            # 10 k gold, 4 k tv
    | {_NUMBER} \s* (?: % | ° | "|”|″|′′|'' )                    # 50%, 9", 47''
    | {_NUMBER} \s* ['’′] (?![^\W_])                             # 6' (feet), not 90's
    | (?<![\w.]) \d+(?:\.\d+)? \s* (?: x | × | by | \* ) \s* \d   # 16x20, 24 x 24, 3 by 5
    | \$ \s* \d | {_NUMBER} \s* \$                               # $25, 25$
    | \b (?: size | sz | ages? ) \s* \d                          # size 9, ages 6-8
    | \b (?: pack | set | box | case | bundle | lot | bag | pair )s? \s+ of \s+ \d  # pack of 6
    """,
    re.VERBOSE,
)
# A number glued after a word of four or more letters is split off first ("with159 pcs",
# "adapter12”"). Shorter letter runs are model prefixes and stay glued: "ps4", "x100v", "a35w".
_WORD_DIGIT = re.compile(r"(?<=[^\W\d_]{4})(?=\d)")


def has_number_unit(query: str | None) -> bool:
    """True if the query states a quantity: "10 ft", "4k", "32oz", "12-pack", "64gb", "9x12"."""
    return _NUMBER_UNIT.search(_WORD_DIGIT.sub(" ", clean_field(query).lower())) is not None


def n_tokens(query: str | None) -> int:
    """Words as the shopper typed them: whitespace tokens holding a letter or digit."""
    return sum(1 for t in clean_field(query).split() if any(c.isalnum() for c in t))


def phrased(query: str | None) -> bool:
    """True if the query holds a function word that is not a negation cue (PHRASING_WORDS):
    "jacket without a hood that is slim" is phrased, "mens black jacket xl" is keywords."""
    return any(t in PHRASING_WORDS for t in _parse_tokens(query))


# The long-query rule: n_tokens >= LONG_MIN_TOKENS. 6 is the dev 90th percentile of n_tokens
# (numpy linear quantile, rounded up; 14.2% of dev queries, 577 of 4,068). slices_report()
# recomputes the quantile next to this constant, and the share of phrased() queries at each
# length, which is what makes long queries hard.
LONG_MIN_TOKENS = 6
LONG_QUANTILE = 0.9


def query_slices(query: str | None) -> dict[str, bool]:
    """The hard-segment trigger (plan 2.1): negation, number/unit, long, and hard = any."""
    negation = bool(negations(query))
    number_unit = has_number_unit(query)
    long = n_tokens(query) >= LONG_MIN_TOKENS
    return {
        "negation": negation,
        "number_unit": number_unit,
        "long": long,
        "hard": negation or number_unit or long,
    }


# ------------------------------------------------------------------------------- slice tables

SLICES = ("negation", "number_unit", "long", "hard")


def slice_table(split: str):
    """One row per query: (query_id, query_norm, source, n_tokens, negated_terms,
    checkable_terms, negation_cues, negation, negation_checkable, number_unit, long, hard).

    negation_checkable marks the negation queries the violation metric can score: at least one
    negated term the query does not also use outside its negation (checkable_terms()). Test
    reads us_test_candidates.parquet, whose query text is not a label.
    """
    import polars as pl

    from esci_search import runs

    queries = (
        runs.candidates(split)
        .select("query_id", "query", "query_norm", "source")
        .unique("query_id")
        .sort("query_id")
    )
    rows = []
    for text in queries["query"].to_list():
        found = negations(text)
        terms = list(dict.fromkeys(" ".join(n.terms) for n in found))
        checkable = [t for t in terms if not mentions_term(text, t)]
        number_unit = has_number_unit(text)
        length = n_tokens(text)
        rows.append(
            {
                "n_tokens": length,
                "negated_terms": terms,
                "checkable_terms": checkable,
                "negation_cues": list(dict.fromkeys(n.cue for n in found)),
                "negation": bool(found),
                "negation_checkable": bool(checkable),
                "number_unit": number_unit,
                "long": length >= LONG_MIN_TOKENS,
            }
        )
    flags = pl.DataFrame(
        rows,
        schema={
            "n_tokens": pl.Int32,
            "negated_terms": pl.List(pl.String),
            "checkable_terms": pl.List(pl.String),
            "negation_cues": pl.List(pl.String),
            "negation": pl.Boolean,
            "negation_checkable": pl.Boolean,
            "number_unit": pl.Boolean,
            "long": pl.Boolean,
        },
    )
    return pl.concat([queries.drop("query"), flags], how="horizontal").with_columns(
        hard=pl.col("negation") | pl.col("number_unit") | pl.col("long")
    )


def _counts(frame) -> dict:
    out = {"n_queries": frame.height}
    for s in SLICES:
        k = int(frame[s].sum())
        out[s] = {"n": k, "share": round(k / frame.height, 4) if frame.height else None}
    return out


def _long_rule(dev) -> dict:
    """The long-rule derivation on dev: the quantile behind LONG_MIN_TOKENS, and how often
    queries of each length are phrased()."""
    import numpy as np
    import polars as pl

    from esci_search import runs

    lengths = dev["n_tokens"].to_numpy()
    q = float(np.quantile(lengths, LONG_QUANTILE))
    texts = runs.candidates("dev").unique("query_id").select("query_id", "query")
    joined = dev.select("query_id", "n_tokens").join(texts, on="query_id", how="left")
    joined = joined.with_columns(
        phrased=pl.Series([phrased(t) for t in joined["query"].to_list()], dtype=pl.Boolean)
    )
    by_length = {}
    for k in range(1, 11):
        sub = (
            joined.filter(pl.col("n_tokens") == k)
            if k < 10
            else joined.filter(pl.col("n_tokens") >= k)
        )
        by_length[str(k) if k < 10 else "10+"] = {
            "n": sub.height,
            "phrased_share": round(float(sub["phrased"].mean()), 4) if sub.height else None,
        }
    at_least = joined.filter(pl.col("n_tokens") >= LONG_MIN_TOKENS)["phrased"]
    shorter = joined.filter(pl.col("n_tokens") < LONG_MIN_TOKENS)["phrased"]
    return {
        "min_tokens": LONG_MIN_TOKENS,
        "rule": f"ceil of the dev {LONG_QUANTILE:.0%} quantile of n_tokens (numpy linear)",
        "dev_quantile_value": q,
        "derived_min_tokens": int(np.ceil(q)),
        "dev_quantiles": {
            f"q{int(p * 100)}": float(np.quantile(lengths, p)) for p in (0.5, 0.75, 0.9, 0.95, 0.99)
        },
        "dev_mean": round(float(lengths.mean()), 4),
        "dev_share_at_least": {
            str(k): round(float((lengths >= k).mean()), 4) for k in range(4, 10)
        },
        "phrased": {
            "definition": "a parse token in PHRASING_WORDS: the module's function words "
            "(stopwords, articles, pronouns, auxiliaries, prepositions, conjunctions) minus "
            "the negation cues",
            "dev_by_n_tokens": by_length,
            "dev_share_long": round(float(at_least.mean()), 4),
            "dev_share_not_long": round(float(shorter.mean()), 4),
        },
    }


def _violation_flags(run, split: str, template: str, k: int):
    """negation_violations() without the split check. Never call it on test outside the gate."""
    import polars as pl

    from esci_search import evaluator

    scored = slice_table(split).filter("negation_checkable").select("query_id", "checkable_terms")
    rows = run.select("query_id", "product_id", "score").join(scored, on="query_id")
    missing = scored.join(rows.select("query_id").unique(), on="query_id", how="anti").height
    if missing:
        raise ValueError(
            f"the run has no rows for {missing} of the {scored.height} scored {split} "
            "negation queries; the rate's denominator is all of them"
        )
    # Only items scoring at least the k-th best score of their query can reach the top k. Ties
    # at that score stay in, so the tie-aware probability is exact.
    kth = pl.col("score").top_k(k).min().over("query_id")
    near = rows.filter(pl.col("score") >= kth)
    fields = list(TEMPLATES[template])
    ids = near["product_id"].unique().implode()
    products = product_frame(columns=fields).filter(pl.col("product_id").is_in(ids))
    near = near.join(products, on="product_id", how="left")
    docs = doc_texts(near.select(fields), template).to_list()
    terms = near["checkable_terms"].to_list()
    near = near.select("query_id", "product_id").with_columns(
        violated=pl.Series([any(mentions_term(d, t) for t in ts) for d, ts in zip(docs, terms)])
    )
    rows = rows.join(near, on=["query_id", "product_id"], how="left").with_columns(
        pl.col("violated").fill_null(False)
    )
    flags = evaluator.evaluate_flags(rows, cutoffs=(k,), flag="violated")
    return flags.select("query_id", "n_ranked", f"flagged@{k}")


def negation_violations(run, split: str, template: str = DEFAULT_TEMPLATE, k: int = 1):
    """Per scored negation query of a train or dev run: the tie-aware chance that its top k
    holds a product whose doc_text(template) mentions a checkable negated term.

    The negation slice's error (plan 2.5) is the mean of flagged@1 over the returned rows. The
    denominator is fixed here, and only here: the negation queries with at least one checkable
    term (slice_table()'s negation_checkable). The others can never violate and are reported as
    a count, never scored. run: (query_id, product_id, score), Protocol A or B, covering every
    scored query. Returns (query_id, n_ranked, flagged@k), one row per scored query.

    Test is refused. The rate needs no labels, but a system's test violation rate is a
    pre-registered secondary-family outcome, computed only by sealed_negation_violations()
    inside the ledgered family read (docs/architecture.md, Test sealing).
    """
    if split not in ("train", "dev"):
        raise PermissionError(
            "the negation violation rate on test is a family-read outcome: use "
            "sealed_negation_violations(run_file) after sealing.open_test_qrels(<family>, "
            "run_files=(run_file, ...)) has ledgered the read"
        )
    return _violation_flags(run, split, template, k)


def sealed_negation_violations(run_file: Path | str, template: str = DEFAULT_TEMPLATE, k: int = 1):
    """negation_violations() for a frozen test run file, only inside a family read.

    Nothing else stops this computation, because it needs no labels, so the gate is the access
    ledger: it must already hold a family read (sealing.FAMILIES) whose run_files list this
    file with its current sha256. sealing.open_test_qrels("family1", run_files=(...)) writes
    that line before it returns anything. Like every family-read output, the per-query rows
    belong in ESCI_DATA/sealed/, and only the pre-registered aggregate is printed.
    """
    import polars as pl

    from esci_search import sealing

    path = Path(run_file)
    digest = _sha256_file(path)
    ledgered = any(
        entry.get("kind") == "family_read"
        and entry.get("purpose") in sealing.FAMILIES
        and digest in (entry.get("run_files") or {}).values()
        for entry in sealing.ledger_entries()
    )
    if not ledgered:
        raise PermissionError(
            f"{path.name} (sha256 {digest[:12]}) is in no family read of the access ledger: the "
            "test negation violation rate is read only inside family1/family2"
        )
    return _violation_flags(pl.read_parquet(path), "test", template, k)


def negation_metric_report(split: str = "dev", template: str = DEFAULT_TEMPLATE) -> dict:
    """The negation error metric on the judged pairs of a split's negation slice (train or dev).

    The metric (plan 2.5) is the share of negation queries whose top-1 product mentions a
    checkable negated term (negation_violated()). Its denominator is the negation queries with
    at least one checkable term; the others can never violate and are counted, not scored.
    Reported: the label mix of violating and clean candidates, the rate of a random top-1, and
    what a ranking that is perfect on the labels (linear_corrected gains) reaches: on average
    over its order inside tied labels, and at the best and worst such order. Every rate comes
    from evaluator.evaluate_flags on an in-memory run. It reads labels, so test is refused.
    """
    import polars as pl

    from esci_search import evaluator, runs

    if split not in ("train", "dev"):
        raise PermissionError("negation_metric_report reads ESCI labels: train or dev only")
    table = slice_table(split).filter(pl.col("negation"))
    checkable = dict(table.select("query_id", "checkable_terms").iter_rows())
    pairs = (
        runs.candidates(split)
        .join(table.select("query_id"), on="query_id")
        .join(runs.labels(split), on=["query_id", "product_id"])
    )
    fields = list(TEMPLATES[template])
    products = product_frame(columns=fields).filter(
        pl.col("product_id").is_in(pairs["product_id"].unique().implode())
    )
    pairs = pairs.join(products, on="product_id", how="left")
    docs = doc_texts(pairs.select(fields), template).to_list()
    violated = [
        any(mentions_term(doc, t) for t in checkable[q])
        for q, doc in zip(pairs["query_id"].to_list(), docs)
    ]
    gains = evaluator.GAINS["linear_corrected"]
    rank = {label: i for i, label in enumerate(sorted(gains, key=gains.get))}  # I < C < S < E
    pairs = pairs.with_columns(violated=pl.Series(violated, dtype=pl.Boolean)).with_columns(
        label_rank=pl.col("esci_label").replace_strict(rank, return_dtype=pl.Float64)
    )
    scored_ids = table.filter("negation_checkable")["query_id"].implode()
    scored = pairs.filter(pl.col("query_id").is_in(scored_ids))

    def top1(score: pl.Expr) -> float:
        run = scored.select("query_id", "product_id", score.alias("score"), "violated")
        flags = evaluator.evaluate_flags(run, cutoffs=(1,), flag="violated")
        return round(float(flags["flagged@1"].mean()), 4)

    mix = {}
    for name, flag in (("violating", True), ("clean", False)):
        labels = scored.filter(pl.col("violated") == flag)["esci_label"]
        mix[name] = {
            "n": labels.len(),
            "shares": {k: round(float((labels == k).mean()), 4) for k in evaluator.LABELS},
        }
    violated_q = pl.col("violated").cast(pl.Float64)
    return {
        "split": split,
        "template": template,
        "definition": "share of negation queries with a checkable term whose top-1 product "
        "mentions one (text.negation_violated on doc_text(template))",
        "negation_queries": table.height,
        "scored_queries": scored["query_id"].n_unique(),
        "queries_without_checkable_term": int((~table["negation_checkable"]).sum()),
        "judged_pairs": pairs.height,
        "scored_pairs": scored.height,
        "violating_pairs": int(scored["violated"].sum()),
        "label_mix": mix,
        "top1_violation_rate": {
            "random": top1(pl.lit(0.0)),
            "label_perfect_expected": top1(pl.col("label_rank")),
            "label_perfect_best_order": top1(2 * pl.col("label_rank") - violated_q),
            "label_perfect_worst_order": top1(2 * pl.col("label_rank") + violated_q),
        },
        "gain_table": "linear_corrected",
    }


ABLATION_TEMPLATES = ("tbcb", "tbcd")


def slices_report(negation_metric: bool = True) -> dict:
    """Per-split slice counts, overall and per ESCI source, the long-rule derivation and, with
    negation_metric, the negation metric on dev for the default template and the input-length
    ablation (which needs a fresh cleaned catalog cache: `uv run esci text cache`)."""
    import polars as pl

    from esci_search import runs

    report: dict = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": "agent-written (2026-10-28); regenerate with `uv run esci text slices`",
        "definitions": {
            "negation": "negations(query) finds at least one negated content word",
            "negation_checkable": "a negation query with a term it does not also use outside "
            "the negation (checkable_terms); the negation metric's denominator",
            "number_unit": "a number with a unit (also across a hyphen, 12-pack), a dimension "
            "(16x20), a price ($25, 25$), a size or an age",
            "long": f"n_tokens(query) >= {LONG_MIN_TOKENS}",
            "hard": "negation or number_unit or long (plan 2.1 hard-segment trigger)",
        },
        "splits": {},
    }
    train_queries = runs.candidates("train").unique("query_id")["query"].to_list()
    started = time.perf_counter()
    for q in train_queries:
        query_slices(q)
    report["timing"] = {
        "query_slices_train_seconds": round(time.perf_counter() - started, 3),
        "train_queries": len(train_queries),
        "note": "one process on DONG; machine-dependent",
    }
    tables = {split: slice_table(split) for split in ("train", "dev", "test")}
    report["long_rule"] = _long_rule(tables["dev"])

    for split, table in tables.items():
        entry = _counts(table)
        negation = table.filter(pl.col("negation"))
        entry["negation_checkable"] = {
            "n": int(negation["negation_checkable"].sum()),
            "without_checkable_term": int((~negation["negation_checkable"]).sum()),
        }
        entry["by_source"] = {
            source: _counts(table.filter(pl.col("source") == source))
            for source in sorted(table["source"].unique().to_list())
        }
        cues = table.select(pl.col("negation_cues").explode()).drop_nulls()["negation_cues"]
        entry["negation_cue_queries"] = dict(
            sorted(cues.value_counts().iter_rows(), key=lambda r: (-r[1], r[0]))
        )
        source_neg = table["source"] == "negations"
        flagged = table["negation"]
        entry["negation_vs_esci_source"] = {
            "flagged_and_source_negations": int((flagged & source_neg).sum()),
            "flagged_other_sources": int((flagged & ~source_neg).sum()),
            "source_negations_not_flagged": int((~flagged & source_neg).sum()),
            "source_negations": int(source_neg.sum()),
        }
        if split == "dev":  # the recall audit judges these (results/negation_precision.json)
            entry["negation_vs_esci_source"]["not_flagged_query_ids"] = (
                table.filter(~flagged & source_neg)["query_id"].sort().to_list()
            )
        report["splits"][split] = entry
    if negation_metric:
        report["negation_metric"] = negation_metric_report("dev")
        report["negation_metric_ablation"] = {
            t: negation_metric_report("dev", t) for t in ABLATION_TEMPLATES
        }
    return report


def write_slices_report(path: Path | None = None) -> Path:
    """Write results/slices.json (small, committed)."""
    path = path or config.results_dir() / "slices.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(slices_report(), indent=2) + "\n"
    _write_atomically(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))
    return path


# ------------------------------------------------------------------------------ catalog facts

# A number glued to a unit spelling that lexical_normalize() maps (32oz, 10in, 5lbs, 12v, 3m).
_GLUED_UNIT = re.compile(
    r"(?<![^\W\d_])\d+(?:\.\d+)?(?:"
    + "|".join(sorted(set(_UNIT_SYNONYMS) | set(_UNIT_SYNONYMS.values()), key=len, reverse=True))
    + r")(?![^\W_])"
)
# What catalog_facts() counts in titles, each with the rule that decides it.
_TITLE_FACTS = {
    "inch_mark_after_number": ("_INCH_MARK finds an inch mark after a digit", _INCH_MARK),
    "feet_inches": ("_FEET_INCHES finds a foot mark between two digits (5'5\")", _FEET_INCHES),
    "foot_mark_before_x_or_dimension_letter": (
        "a foot mark after a digit and before x+number or a lone l/w/h/d (10'x10', 8'L)",
        re.compile(r"(?<=\d)['’′](?=x\s*\d|[lwhd](?![^\W_]))", re.IGNORECASE),
    ),
    "digit_then_letter": (
        (
            "a digit directly followed by a letter: every place the split rule acts (32oz, 4k, "
            "1st, 90s, b07...)"
        ),
        re.compile(r"\d[^\W\d_]"),
    ),
    "number_glued_to_unit": (
        "a number glued to a unit spelling of _UNIT_SYNONYMS, keys or values (32oz, 10in, 12v)",
        _GLUED_UNIT,
    ),
}
STEPS = ("invisible", "c1", "entities", "tags", "nfkc")
PAIR_TOKENIZER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def _pair_tokens(template: str = DEFAULT_TEMPLATE) -> dict:
    """Cross-encoder tokens of (query, doc_text(template)) over every judged train+dev pair:
    [CLS] query [SEP] document [SEP], nothing truncated. Needs the cached MiniLM tokenizer."""
    import numpy as np
    import polars as pl

    from esci_search import runs

    try:
        import huggingface_hub
        import tokenizers

        path = huggingface_hub.hf_hub_download(
            PAIR_TOKENIZER, "tokenizer.json", local_files_only=True
        )
    except Exception as e:  # noqa: BLE001 - not installed, or offline and not cached
        return {"status": "skipped", "reason": f"{type(e).__name__}: {e}"[:300]}
    tok = tokenizers.Tokenizer.from_file(path)
    tok.no_truncation()
    tok.no_padding()
    pairs = pl.concat([runs.candidates(s).select("query", "product_id") for s in ("train", "dev")])
    fields = list(TEMPLATES[template])
    products = product_frame(columns=fields).filter(
        pl.col("product_id").is_in(pairs["product_id"].unique().implode())
    )
    pairs = pairs.join(products, on="product_id", how="left")
    docs = doc_texts(pairs.select(fields), template).to_list()
    encoded = tok.encode_batch(list(zip(pairs["query"].to_list(), docs)))
    lengths = np.array([len(e.ids) for e in encoded])
    return {
        "status": "ok",
        "tokenizer": PAIR_TOKENIZER,
        "template": template,
        "pairs": int(lengths.size),
        **{
            f"p{p}": float(np.quantile(lengths, p / 100, method="inverted_cdf"))
            for p in (50, 90, 99)
        },
        "over_max_len": {str(m): round(float((lengths > m).mean()), 4) for m in (64, 96, 128)},
    }


def catalog_facts() -> dict:
    """The counts behind the cleaning and lexical rules (docs/study/text.md, 2 to 4).

    Per raw field: nulls, whitespace-only values, and the rows each cleaning step changed
    (STEPS: invisible characters deleted, C1 controls mapped, entities decoded, tags stripped,
    NFKC), as recorded by the cleaner itself, plus the rows that end up empty. Per cleaned
    title: the lexical rule counts in _TITLE_FACTS and Latin diacritics. Also the tbc string's
    length in characters and in cross-encoder tokens, the cache build, and tokenizer speed.
    Needs a fresh cleaned catalog cache (`uv run esci text cache`).
    """
    import numpy as np
    import polars as pl

    from esci_search import runs

    source = config.prepared_dir() / "us_products.parquet"
    raw = pl.read_parquet(source, columns=list(PRODUCT_FIELDS.values()))
    fields = {}
    for name, column in PRODUCT_FIELDS.items():
        values = raw[column]
        changed: Counter = Counter()
        blank = empty = newline = bracket = 0
        for v in values.drop_nulls().to_list():
            steps: set[str] = set()
            out = _clean_text(v, steps)
            changed.update(steps)
            blank += not v.strip()
            empty += not out.split()
            newline += "\n" in v
            bracket += "<" in out
        fields[name] = {
            "rows": values.len(),
            "null": values.null_count(),
            "whitespace_only": blank,
            "changed_by_step": {s: changed[s] for s in STEPS},
            "angle_bracket_after_cleaning": bracket,
            "empty_after_cleaning": values.null_count() + empty,
            "raw_values_with_newline": newline,
        }
    frame = product_frame(build=False)
    titles = frame["title"].to_list()
    lowered = [t.lower() for t in titles]
    title_facts = {
        key: {"rule": rule, "titles": sum(1 for t in lowered if pattern.search(t))}
        for key, (rule, pattern) in _TITLE_FACTS.items()
    }
    title_facts["latin_diacritics"] = {
        "rule": "NFKD holds a mark in U+0300-U+036F (what lexical_normalize strips)",
        "titles": sum(
            1
            for t in titles
            if not t.isascii() and _ACCENTS.search(unicodedata.normalize("NFKD", t))
        ),
    }
    queries = [
        q
        for s in ("train", "dev")
        for q in runs.candidates(s).unique("query_id")["query"].to_list()
    ]
    lengths = doc_texts(frame, "tbc").str.len_chars().to_numpy()
    lexical = doc_texts(frame.head(200_000), "tbc", labels=False).to_list()
    started = time.perf_counter()
    tokens = tokenize_many(lexical)
    seconds = time.perf_counter() - started
    built = catalog_cache_status()["built"] or {}
    return {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": "agent-written (2026-10-28); regenerate with `uv run esci text catalog`",
        "clean_version": CLEAN_VERSION,
        "cleaning_sha256": cleaning_fingerprint(),
        "products": raw.height,
        "fields": fields,
        "titles": title_facts,
        "queries_train_dev": {
            "n": len(queries),
            "number_glued_to_unit": sum(1 for q in queries if _GLUED_UNIT.search(q.lower())),
        },
        "tbc_chars": {
            f"p{p}": float(np.quantile(lengths, p / 100, method="inverted_cdf"))
            for p in (50, 90, 99)
        },
        "tbc_pair_tokens_train_dev": _pair_tokens("tbc"),
        "cache": {k: built.get(k) for k in ("build_seconds", "bytes", "rows", "built_utc")},
        "timing": {
            "tokenize_many_200k_tbc_seconds": round(seconds, 2),
            "tokens_per_doc": round(sum(map(len, tokens)) / len(tokens), 1),
            "note": "one process on DONG; machine-dependent",
        },
    }


def write_catalog_facts(path: Path | None = None) -> Path:
    """Write results/text_catalog.json (small, committed)."""
    path = path or config.results_dir() / "text_catalog.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(catalog_facts(), indent=2) + "\n"
    _write_atomically(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))
    return path


# ---------------------------------------------------------------------------- generated docs

# The numbers in the slices fragment and the study guide live in blocks rendered from the
# committed results files, so a rule change cannot leave a stale number in the prose:
# `uv run esci text docs` rewrites them, and tests/test_text.py fails if a block drifts.
DOC_PATHS = (
    config.REPO_ROOT / "docs" / "fragments" / "slices.md",
    config.REPO_ROOT / "docs" / "study" / "text.md",
)
_BLOCK = re.compile(r"(<!-- text:begin (\w+) [^\n]*-->\n)(.*?)(<!-- text:end \2 -->)", re.DOTALL)
RESULT_FILES = ("slices.json", "text_catalog.json", "negation_precision.json")


def _wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes out of n (95% by default)."""
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def precision_summary(items: list[dict]) -> dict:
    """Counts and Wilson 95% intervals for judged items (verdict correct, partial or wrong):
    strict counts only correct, lenient counts partials too."""
    n = len(items)
    count = Counter(item["verdict"] for item in items)
    strict, lenient = count["correct"], count["correct"] + count["partial"]
    return {
        "n": n,
        **{v: count[v] for v in ("correct", "partial", "wrong")},
        "errors": dict(Counter(i["error"] for i in items if i["verdict"] == "wrong")),
        "strict": strict / n,
        "strict_ci": _wilson(strict, n),
        "lenient": lenient / n,
        "lenient_ci": _wilson(lenient, n),
    }


def read_results() -> tuple[dict, dict, dict]:
    """The committed results/slices.json, text_catalog.json and negation_precision.json."""
    return tuple(
        json.loads((config.results_dir() / name).read_text(encoding="utf-8"))
        for name in RESULT_FILES
    )


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _of(k: int, n: int) -> str:
    return f"{k:,} ({100 * k / n:.2f}%)"


def _ci(summary: dict, kind: str, label: str = "Wilson 95% CI ") -> str:
    lo, hi = summary[f"{kind}_ci"]
    return f"{summary[kind]:.2f} ({label}{lo:.2f}–{hi:.2f})"


def _quoted(queries: Iterable[str]) -> str:
    return ", ".join(f'"{q.strip(" ,")}"' for q in queries)


def _mix_rows(metric: dict) -> list[str]:
    rows = []
    for label, name in (("mentions a negated term", "violating"), ("does not", "clean")):
        mix = metric["label_mix"][name]
        shares = " | ".join(_pct(mix["shares"][k]) for k in "ESCI")
        rows.append(f"| {label} | {mix['n']:,} | {shares} |")
    return rows


def _rates(metric: dict) -> str:
    r = metric["top1_violation_rate"]
    return (
        f"A random top-1 violates on {_pct(r['random'])} of the {metric['scored_queries']} scored "
        "queries. A ranking that is perfect on the ESCI labels violates on "
        f"{_pct(r['label_perfect_best_order'])} to {_pct(r['label_perfect_worst_order'])} of "
        "them, depending only on how it orders candidates that share a label "
        f"({_pct(r['label_perfect_expected'])} on average over those orders)."
    )


def _fragment_blocks(slices: dict, precision: dict) -> dict[str, str]:
    split = slices["splits"]
    n = {x: split[x]["n_queries"] for x in split}
    metric = slices["negation_metric"]
    current = precision_summary(precision["samples"]["current"]["items"])
    v1 = precision_summary(precision["samples"]["v1"]["items"])
    procedure = precision["samples"]["current"]["procedure"]
    audit = precision["recall_audit"]["items"]
    missed = [i["query"] for i in audit if i["verdict"] == "missed exclusion"]
    agree = {x: split[x]["negation_vs_esci_source"] for x in split}
    rejected = agree["dev"]["source_negations_not_flagged"]
    phrased = slices["long_rule"]["phrased"]
    examples = [
        "i might not say it out loud",
        "do not give into the war within shirt",
        "c3po does not like sand",
    ]
    verdicts = {i["query"]: i["verdict"] for i in audit}
    if any(verdicts.get(q) != "no exclusion" for q in examples):
        raise ValueError("a recall example is no longer a judged reject: update the examples")
    blocks = {}
    blocks["counts"] = "\n".join(
        [
            (
                f"Counts (agent-run {slices['generated_utc'][:10]}, `results/slices.json`; test uses "
                "`us_test_candidates.parquet`, whose query text is not a label):"
            ),
            "",
            f"| Slice | train ({n['train']:,}) | dev ({n['dev']:,}) | test ({n['test']:,}) |",
            "|---|---:|---:|---:|",
            *_slice_rows(split, "long"),
        ]
    )
    blocks["long_share"] = (
        f"From {LONG_MIN_TOKENS} words on, {_pct(phrased['dev_share_long'])} of dev queries "
        f"contain a function word, against {_pct(phrased['dev_share_not_long'])} of shorter "
        "ones: long queries are phrased rather than typed as keywords."
    )
    sources = sorted(split["train"]["by_source"].items(), key=lambda s: -s[1]["n_queries"])
    rows = []
    for source, _ in sources:
        cells = []
        for x in split:
            c = split[x]["by_source"][source]
            cells.append(f"{c['n_queries']:,}; " + " / ".join(f"{c[s]['n']:,}" for s in SLICES))
        rows.append(f"| {source} | " + " | ".join(cells) + " |")
    blocks["by_source"] = "\n".join(
        [
            "By ESCI sampling source (queries; negation / number_unit / long / hard):",
            "",
            "| Source | train | dev | test |",
            "|---|---|---|---|",
            *rows,
        ]
    )
    dev_agree, test_agree = agree["dev"], agree["test"]
    test_share = test_agree["flagged_and_source_negations"] / test_agree["source_negations"]
    dev_share = dev_agree["flagged_and_source_negations"] / dev_agree["source_negations"]
    blocks["source_agreement"] = (
        "**Against ESCI's own `negations` source.** Every query in that source contains "
        '"without" or "not": Amazon sampled it with a regex that also catches book titles and '
        f"slogans. The parser flags {dev_agree['flagged_and_source_negations']} of the "
        f"{dev_agree['source_negations']} dev queries in it ({_pct(dev_share)}) and "
        f"{test_agree['flagged_and_source_negations']} of {test_agree['source_negations']} "
        f"test queries ({_pct(test_share)}). It also flags "
        f"{dev_agree['flagged_other_sources']} dev and {test_agree['flagged_other_sources']} "
        'test queries from other sources, mostly "X free", "no X" and "non X" queries that the '
        f"ESCI regex never looked for. Of the {rejected} dev `negations` queries it rejects, "
        f"{len(missed)} are real exclusions it misses ({_quoted(missed)}). The other "
        f"{rejected - len(missed)} are titles, slogans, names and sentences "
        f"({_quoted(examples)}). Every verdict is in `results/negation_precision.json`."
    )
    cues = ", ".join(f"{k} {v}" for k, v in split["dev"]["negation_cue_queries"].items())
    blocks["cues"] = f"Cue counts on dev, in queries: {cues}."
    errors = [
        f"| {i['query']} | {', '.join(i['terms'])} | {i['verdict']}: {i['note']} |"
        for i in precision["samples"]["current"]["items"]
        if i["verdict"] != "correct"
    ]
    blocks["precision"] = "\n".join(
        [
            (
                f"I judged a fresh random draw of {current['n']} of the "
                f"{len(procedure['population_query_ids'])} dev negation queries that no earlier "
                f"judging, review, test or doc had cited ({len(procedure['excluded'])} were "
                "excluded; the draw and every verdict are in `results/negation_precision.json`). "
                f"{current['correct']} are correct, {current['partial']} partial and "
                f"{current['wrong']} wrong: query-level precision is **{_ci(current, 'strict')} "
                f"strict and {_ci(current, 'lenient', '')} counting partials**. Version 1 of the "
                f"parser, frozen on train before dev was read, scored {_ci(v1, 'strict')} strict "
                f"on its own draw of {v1['n']}."
            ),
            "",
            "The draw's errors and partials:",
            "",
            "| Query | Extracted | Verdict |",
            "|---|---|---|",
            *errors,
        ]
    )
    scored, negs = metric["scored_queries"], metric["negation_queries"]
    blocks["metric"] = "\n".join(
        [
            (
                'Terms the query itself uses outside the negation are skipped ("guitar starter kit '
                f'without guitar"): {metric["queries_without_checkable_term"]} of the {negs} dev '
                "negation queries keep no checkable term, so they are counted and never scored. On "
                f"the {metric['judged_pairs']:,} judged dev pairs of the {negs} negation queries, the "
                f"metric scores the {metric['scored_pairs']:,} pairs of the other {scored} queries, "
                "with title + brand + color text:"
            ),
            "",
            "| Candidate | Pairs | E | S | C | I |",
            "|---|---:|---:|---:|---:|---:|",
            *_mix_rows(metric),
            "",
            _rates(metric),
        ]
    )
    test_checkable = split["test"]["negation_checkable"]
    test_negs = test_checkable["n"] + test_checkable["without_checkable_term"]
    rates = metric["top1_violation_rate"]
    blocks["prereg"] = "\n".join(
        [
            (
                "- **Metric:** the share of scored negation queries whose top-1 product's "
                '`doc_text("tbc")` mentions a checkable negated term: the mean of tie-aware '
                "flagged@1 from `text.negation_violations(run, split)`."
            ),
            (
                "- **Denominator:** the negation queries with at least one checkable term "
                f'(`slice_table(split)["negation_checkable"]`): {scored} of {negs} on dev, '
                f"{test_checkable['n']} of {test_negs} on test (counted from query text). The others "
                "can never violate; they are reported as a count and never scored."
            ),
            (
                "- **Test:** computed only inside the family read, by "
                "`text.sealed_negation_violations(run_file)`, which refuses a run file that no "
                "family read in the access ledger lists. `text.negation_violations` refuses test."
            ),
            (
                f"- **Dev reference points (tbc):** random top-1 {_pct(rates['random'])}, "
                f"label-perfect {_pct(rates['label_perfect_best_order'])} to "
                f"{_pct(rates['label_perfect_worst_order'])}."
            ),
        ]
    )
    return blocks


def _slice_rows(split: dict, long_label: str) -> list[str]:
    rows = []
    for s in SLICES:
        cells = " | ".join(_of(split[x][s]["n"], split[x]["n_queries"]) for x in split)
        rows.append(f"| {long_label if s == 'long' else s} | {cells} |")
    return rows


def _guide_blocks(slices: dict, catalog: dict, precision: dict) -> dict[str, str]:
    split = slices["splits"]
    n = {x: split[x]["n_queries"] for x in split}
    metric = slices["negation_metric"]
    current = precision_summary(precision["samples"]["current"]["items"])
    v1 = precision_summary(precision["samples"]["v1"]["items"])
    audit = precision["recall_audit"]["items"]
    missed = sum(i["verdict"] == "missed exclusion" for i in audit)
    agree = {x: split[x]["negation_vs_esci_source"] for x in split}
    rejected = agree["dev"]["source_negations_not_flagged"]
    recall = agree["dev"]["flagged_and_source_negations"] / agree["dev"]["source_negations"]
    titles, products, fields = catalog["titles"], catalog["products"], catalog["fields"]
    phrased = slices["long_rule"]["phrased"]
    by_length = phrased["dev_by_n_tokens"]
    at_least = slices["long_rule"]["dev_share_at_least"]
    quantile = slices["long_rule"]["dev_quantile_value"]
    long_test = split["test"]["long"]["n"]
    blocks = {}

    bullets = fields["bullets"]
    non_null = bullets["rows"] - bullets["null"]
    blocks["bullets_newline"] = (
        "ESCI stores bullet points as newline-separated lines without final punctuation: "
        f"{_pct(bullets['raw_values_with_newline'] / non_null)} of the {non_null:,} non-null "
        "bullet fields contain a newline."
    )
    rows = []
    for name, f in fields.items():
        steps = " | ".join(f"{f['changed_by_step'][s]:,}" for s in STEPS)
        rows.append(
            f"| {name} | {f['null']:,} | {steps} | {f['angle_bracket_after_cleaning']:,} | "
            f"{f['empty_after_cleaning']:,} |"
        )
    desc, cache = fields["description"], catalog["cache"]
    blocks["catalog_table"] = "\n".join(
        [
            (
                f"Facts behind these choices ({products:,} US products, `results/text_catalog.json`, "
                f"cleaning version {catalog['clean_version']}). A step column counts the rows that "
                "step changed, as the cleaner records them:"
            ),
            "",
            (
                "| Field | Null | Invisible | C1 | Entities | Tags | NFKC | Keep a literal `<` | "
                "Empty after cleaning |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
            (
                f"{desc['empty_after_cleaning'] - desc['null']:,} descriptions are empty after "
                f"cleaning although not null: {desc['whitespace_only']} hold only whitespace, the "
                "rest only markup or invisible characters. The cache builds in "
                f"{cache['build_seconds']} s on one process and takes {cache['bytes'] / 1e6:.1f} MB."
            ),
        ]
    )
    chars, pair = catalog["tbc_chars"], catalog["tbc_pair_tokens_train_dev"]
    if pair["status"] == "ok":
        tokens = (
            f" In the cross-encoder's tokens ({pair['tokenizer']}; [CLS] query [SEP] document "
            f"[SEP]; all {pair['pairs']:,} judged train+dev pairs), the tbc pair has p50 "
            f"{pair['p50']:.0f}, p90 {pair['p90']:.0f} and p99 {pair['p99']:.0f}: "
            f"{_pct(pair['over_max_len']['64'])} of pairs exceed 64 tokens and "
            f"{_pct(pair['over_max_len']['128'], 2)} exceed 128."
        )
    else:
        tokens = f" (Pair tokens were skipped: {pair['reason']}.)"
    blocks["tbc_lengths"] = (
        f"On the catalog, the tbc string has p50 {chars['p50']:.0f}, p90 {chars['p90']:.0f} and "
        f"p99 {chars['p99']:.0f} characters.{tokens}"
    )
    queries = catalog["queries_train_dev"]

    def titled(key: str) -> str:
        return _of(titles[key]["titles"], products).replace(" (", " titles (", 1)

    blocks["lexical_table"] = "\n".join(
        [
            "| Step | Example | Why (data: `results/text_catalog.json`) |",
            "|---|---|---|",
            (
                '| Clean first | `&#34;bed swing&#34;` → `"bed swing"` | Raw queries carry entities '
                "and invisible characters, so `tokenize` runs `clean_field` first, as every query "
                "helper does. Catalog text is already clean, and the pass changes nothing there |"
            ),
            "| NFKC, lowercase | `ＵＳＢ` → `usb` | Full-width and compatibility forms |",
            (
                "| Strip Latin diacritics (NFKD, drop U+0300–U+036F, NFC) | `Pokémon` → `pokemon` | "
                f"{titled('latin_diacritics')} carry diacritics; shoppers type without accents. Only "
                "the Latin/Greek/Cyrillic combining block is dropped, so other scripts are not "
                "mangled |"
            ),
            (
                "| `w/o`, `w/` | `case w/o lid` → `case without lid`; `w/ o-ring` → `with o-ring` | "
                "Seller shorthand. Without it `w/o` would be two junk tokens, `w` and `o` |"
            ),
            (
                '| Inch and foot marks after a number | `55" TV` → `55 inch tv`; `5\'5"` → '
                "`5 ft 5 inch`; `90's` is not feet | "
                f"{titled('inch_mark_after_number')} put an inch mark after a number, "
                f"{titles['feet_inches']['titles']:,} write feet and inches, and "
                f"{titles['foot_mark_before_x_or_dimension_letter']['titles']:,} glue a foot mark to "
                "a dimension (`10'x10'`). The foot rule refuses a mark followed by a letter, so "
                "`90's` is not read as 90 feet |"
            ),
            (
                "| Drop apostrophes inside words | `men's` → `mens` → stem `men` | Shoppers type "
                '"mens", "levis". Without this, `men\'s` would leave a stray `s` token in most '
                "apparel titles |"
            ),
            (
                f"| Split letters from digits | `32oz` → `32 oz` | {titled('number_glued_to_unit')} "
                f"glue a number to a unit, and so do {queries['number_glued_to_unit']:,} of the "
                f"{queries['n']:,} train+dev queries; {titled('digit_then_letter')} have a digit "
                "directly followed by a letter (`32oz`, `4k`, `1st`, `90s`, `B07...`), every place "
                "the split acts. Both sides are split the same way |"
            ),
            (
                "| Unit spellings after a number | `5 lbs` = `5 pounds` = `5lb` → `5 lb` | Snowball "
                'leaves `lbs` alone (no vowel), so "5 lb" and "5 lbs" would never meet. `in` is '
                'mapped only when no number or number word follows, so "2 in 1" and "3 in one" '
                "survive |"
            ),
            (
                "| `[^\\W_]+` | `usb-c` → `usb`, `c` | Unlike bm25s's default `\\w\\w+`, single "
                'characters stay. "2 pack", "size 6", "vitamin d" and "usb c" carry meaning |'
            ),
            "| Stopwords, then stem | `the bar with no nuts` → `bar nut` | See 4.3 and 4.4 |",
        ]
    )
    timing = catalog["timing"]
    seconds = timing["tokenize_many_200k_tbc_seconds"]
    blocks["throughput"] = (
        f"`tokenize_many` cuts 200,000 tbc strings (labels off) in {seconds} s on one process, "
        f"about {seconds * products / 200_000:.0f} s for the catalog, at "
        f"{timing['tokens_per_doc']} tokens per document (agent-run "
        f"{catalog['generated_utc'][:10]} on DONG, `clean_field` pass included)."
    )
    scored, negs = metric["scored_queries"], metric["negation_queries"]
    blocks["guide_metric"] = "\n".join(
        [
            (
                f"Validation on dev ({negs} negation queries, {scored} of them scored; "
                f"{metric['scored_pairs']:,} scored judged pairs; title + brand + color text):"
            ),
            "",
            "| Candidate | Pairs | E | S | C | I |",
            "|---|---:|---:|---:|---:|---:|",
            *_mix_rows(metric),
            "",
            _rates(metric),
        ]
    )
    tbcb, tbcd = (
        slices["negation_metric_ablation"]["tbcb"],
        slices["negation_metric_ablation"]["tbcd"],
    )

    def flagged(m: dict) -> str:
        return _pct(m["violating_pairs"] / m["scored_pairs"])

    def e_gap(m: dict) -> str:
        mix = m["label_mix"]
        return f"{_pct(mix['violating']['shares']['E'])} vs {_pct(mix['clean']['shares']['E'])}"

    blocks["ablation"] = (
        "Compute it on the default `tbc` text. Adding bullets raises the flagged share to "
        f"{flagged(tbcb)} of scored pairs (from {flagged(metric)}) and shrinks the Exact gap "
        f"between violating and clean candidates ({e_gap(tbcb)}, against {e_gap(metric)} on "
        f"tbc); adding the description gives {flagged(tbcd)} ({e_gap(tbcd)}). Long text "
        "mentions the term in other senses."
    )
    blocks["nu_share"] = (
        "Shares of queries: "
        + ", ".join(
            f"{x} {_pct(split[x]['number_unit']['n'] / split[x]['n_queries'], 2)}" for x in split
        )
        + "."
    )
    long_rows = [
        f"| {k} | {by_length[str(k)]['n']:,} | {_pct(at_least[str(k)])} | "
        f"{_pct(by_length[str(k)]['phrased_share'])} |"
        for k in (4, 5, 6, 7)
    ]
    blocks["long_rule"] = "\n".join(
        [
            "| Words | Queries | Share with ≥ this many | Share containing a function word |",
            "|---:|---:|---:|---:|",
            *long_rows,
            "",
            (
                f"N = ceil(dev 90th percentile, numpy linear) = {quantile} → **{LONG_MIN_TOKENS}**. "
                f"From {LONG_MIN_TOKENS} words on, {_pct(phrased['dev_share_long'])} of dev queries "
                f"are phrased (`phrased()`), against {_pct(phrased['dev_share_not_long'])} of "
                f"shorter ones. The slice has {long_test:,} test queries, against the plan's "
                "~400–550."
            ),
        ]
    )
    checkable = " | ".join(f"{split[x]['negation_checkable']['n']:,}" for x in split)
    source_cells = " | ".join(
        f"{agree[x]['flagged_and_source_negations']:,} / {agree[x]['source_negations']:,}"
        for x in split
    )
    speed = slices["timing"]
    per_query = 1e6 * speed["query_slices_train_seconds"] / speed["train_queries"]
    error_kinds = ", ".join(f"{k} {v}" for k, v in sorted(current["errors"].items()))
    blocks["measured"] = "\n".join(
        [
            "| Quantity | train | dev | test |",
            "|---|---:|---:|---:|",
            f"| queries | {n['train']:,} | {n['dev']:,} | {n['test']:,} |",
            *_slice_rows(split, f"long (≥{LONG_MIN_TOKENS} words)"),
            f"| negation queries the metric scores | {checkable} |",
            f"| ESCI `negations` queries flagged | {source_cells} |",
            "",
            "Negation parser on dev:",
            (
                f"- **Precision, current parser:** on a fresh draw of {current['n']} flagged dev "
                f"queries, {current['correct']} correct, {current['partial']} partial and "
                f"{current['wrong']} wrong: {_ci(current, 'strict')} strict and "
                f"{_ci(current, 'lenient', '')} counting partials. Errors by kind: {error_kinds}. The "
                "rules were tuned on dev (5.3), so this estimate is optimistic."
            ),
            (
                "- **Precision, version 1** (frozen on train, judged before any dev tuning): "
                f"{_ci(v1, 'strict')} strict on its draw of {v1['n']}."
            ),
            (
                f"- **Recall:** of the {rejected} ESCI `negations` dev queries it rejects, {missed} "
                f"are real exclusions; {rejected - missed} are titles, slogans, names and sentences."
            ),
            (
                f"- **Speed:** `query_slices` takes {speed['query_slices_train_seconds']} s for "
                f"{speed['train_queries']:,} train queries, about {per_query:.0f} µs a query."
            ),
        ]
    )
    blocks["qa3"] = "\n".join(
        [
            (
                f"- **Precision:** {_ci(current, 'strict')} on a fresh draw of {current['n']} dev "
                "queries it flags, judged by the agent. The rules were tuned on dev after version 1, "
                f"so that is optimistic; version 1, frozen on train, scored {v1['strict']:.2f} on its "
                f"draw of {v1['n']}."
            ),
            (
                f"- **Recall:** {_pct(recall)} against ESCI's own regex-sampled `negations` source, "
                f"and {rejected - missed} of the {rejected} rejects are titles, slogans, names or "
                "sentences."
            ),
            (
                "- **Tests:** hand cases for every trap, randomized invariants, and the judged draws "
                "pinned by query id."
            ),
            (
                "- **The error class:** titles and slogans shaped like constraints, which no lexical "
                "rule can separate."
            ),
        ]
    )
    vmix = metric["label_mix"]
    blocks["qa5"] = (
        'The document side marks its own negations: "X free" lists, cues up to four tokens '
        'back in the same clause, "not included" and "sold separately" (also "are not '
        'included", "- not included"), and it ignores "with or without". It matches stems, '
        "needs a contiguous run for phrases, and skips terms the query itself uses outside the "
        f"negation. On dev, violating candidates are {_pct(vmix['violating']['shares']['E'])} "
        f"Exact against {_pct(vmix['clean']['shares']['E'])} for clean ones."
    )
    worst = metric["top1_violation_rate"]["label_perfect_worst_order"]
    blocks["qa6"] = "\n".join(
        [
            (
                f'**6. "A label-perfect ranking violates the negation on up to {_pct(worst, 0)} of '
                "queries. Doesn't that undermine your metric?\"**"
            ),
            (
                "It undermines nDCG, not the metric. Annotators often label a violating product "
                'Exact: a drone with a camera for "rc drone without camera". So nDCG barely sees a '
                "negation fix, which is why the plan measures the slice by violation rate. It is "
                "also why a model trained only on these labels will not learn negation, and why "
                "the targeted fix is a separate feature."
            ),
        ]
    )
    blocks["qa7"] = (
        f"The dev 90th percentile of word count, which is {quantile}. That covers "
        f"{_pct(at_least[str(LONG_MIN_TOKENS)])} of dev; "
        f"{_pct(by_length[str(LONG_MIN_TOKENS)]['phrased_share'], 0)} of {LONG_MIN_TOKENS}-word "
        f"queries contain a function word, against {_pct(by_length['4']['phrased_share'], 0)} "
        f"of 4-word ones. It gives {long_test:,} test queries, above the ~400–550 the slice's "
        "MDD needs. It was picked on dev and frozen as a constant."
    )
    blocks["qa8"] = (
        f"{_pct(titles['number_glued_to_unit']['titles'] / products)} of titles glue a number to "
        'a unit, and shoppers type it both ways. Both sides are split identically, so "ps4" '
        'still matches "ps4" as `ps` + `4`; the cost is a little BM25 specificity, because '
        "proximity is not scored. The lexical layer generates candidates and features, and the "
        "cross-encoder reads the template string."
    )
    blocks["dont"] = "\n".join(
        [
            (
                '- **"The parser understands negation."** It is a lexical rule set with measured '
                f"precision {current['strict']:.2f} on dev, tuned on dev. Say that, and name the "
                "title failure."
            ),
            (
                f'- **"{_pct(recall)} recall"** without saying recall against what. It is agreement '
                "with ESCI's regex-sampled source, most of whose misses are titles."
            ),
            (
                "- **A precision number with no denominator and no draw procedure.** Give n, the "
                "draw, the exclusions, and that the rules were tuned on dev after version 1."
            ),
        ]
    )
    return blocks


def doc_blocks(slices: dict, catalog: dict, precision: dict) -> dict[str, str]:
    """Every generated block of the slices fragment and the study guide, by name."""
    return {**_fragment_blocks(slices, precision), **_guide_blocks(slices, catalog, precision)}


def _render_doc(text_in: str, blocks: dict[str, str]) -> str:
    def replace(m: re.Match) -> str:
        if m.group(2) not in blocks:
            raise KeyError(f"unknown generated block {m.group(2)!r}")
        return f"{m.group(1)}{blocks[m.group(2)]}\n{m.group(4)}"

    return _BLOCK.sub(replace, text_in)


def stale_doc_blocks(paths: Iterable[Path] = DOC_PATHS) -> list[str]:
    """Generated blocks whose text differs from a rendering of the committed results files."""
    blocks = doc_blocks(*read_results())
    stale = []
    for path in paths:
        for m in _BLOCK.finditer(path.read_text(encoding="utf-8")):
            if m.group(2) not in blocks or m.group(3) != blocks[m.group(2)] + "\n":
                stale.append(f"{path.name}:{m.group(2)}")
    return stale


def write_doc_blocks(paths: Iterable[Path] = DOC_PATHS) -> list[Path]:
    """Rewrite the generated blocks of the fragment and the study guide from results/."""
    blocks = doc_blocks(*read_results())
    for path in paths:
        current = path.read_text(encoding="utf-8")
        new = _render_doc(current, blocks)
        if new != current:
            _write_atomically(path, lambda tmp, s=new: tmp.write_text(s, encoding="utf-8"))
    return list(paths)
