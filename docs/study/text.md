# Study guide: the text layer

`src/esci_search/text.py` is the only place a product turns into a string and a string turns into lexical tokens. It also holds the query rules that define the slices and the hard segment. Every lexical score, and every model input of the rungs this project trains and serves, passes through it. Agents wrote it on 2026-10-28 at your request, which waived the plan's hand-write rule. This guide is the price of that waiver: you should be able to rebuild each step on a whiteboard and defend each choice.

**Where the numbers come from.** Every number in a block marked `text:begin` (an HTML comment, invisible when rendered) is rendered from three committed files by `uv run esci text docs`: `results/slices.json` (`esci text slices`), `results/text_catalog.json` (`esci text catalog`) and `results/negation_precision.json` (the judged samples). `tests/test_text.py` fails if a block drifts from those files, or if `results/slices.json` no longer reproduces from the code. After any change to `text.py`, run `esci text cache`, `slices`, `catalog` and `docs`, in that order. Numbers outside the blocks are code constants, or evidence quoted in the change log (5.3) as it was measured when the change was made. Everything was computed on train and dev, plus slice counts on test query text (agent-run, 2026-10-28, on DONG).

## 1. What is in the module

| Part | Functions | Who uses it |
|---|---|---|
| Field cleaning | `clean_field`, `clean_bullets`, `product_frame`, `catalog_cache_status`, `cleaning_fingerprint` | The catalog cache `ESCI_DATA/artifacts/catalog/products_clean.parquet`, built only by `esci text cache` |
| Document template | `doc_text`, `doc_text_expr`, `doc_texts`, `TEMPLATES` | The rungs this project trains and serves (L5–L7), at train and serve time. Not the anchor reproductions: L2 (`zeroshot.py`) and L4 (`finetune_l4.py`) read the raw `product_title`, as the published recipes did |
| Lexical tokens | `lexical_normalize`, `tokenize`, `tokenize_many`, `STOPWORDS`, `TOKEN_PATTERN` | The L1 BM25 scorer and its bm25s index, LTR lexical features |
| Negation | `negations`, `negated_terms`, `checkable_terms`, `mentions_term`, `negation_violated` | The negation slice, its error metric, and the week-6 targeted fix |
| Other query rules | `has_number_unit`, `n_tokens`, `phrased`, `LONG_MIN_TOKENS`, `query_slices` | The slices and the hard-segment trigger |
| Slice metric | `negation_violations` (train, dev), `sealed_negation_violations` (test, family read only) | The negation outcome of the secondary slice family (plan 2.5, 2.6) |
| Reports | `slice_table`, `slices_report`, `negation_metric_report`, `catalog_facts`, `write_doc_blocks` | `results/slices.json`, `results/text_catalog.json`, the generated blocks here and in `docs/fragments/slices.md` |

The one idea behind the whole module: **training/serving skew is a string problem.** If the training script builds "title + brand" one way and the server builds it another way, every offline number is measured on inputs the server never sends. So there is exactly one function per string, and a test that pins the bulk path to the scalar path byte for byte.

## 2. Field cleaning

### 2.1 The pipeline

`clean_field(x)`:
1. `None` or any real NaN becomes `""`: Python's, pandas', and numpy's (`np.float32("nan")` is not a Python `float`, so a plain `isinstance(x, float)` check would print "nan").
2. Repeat until nothing changes (a fixpoint). A guard of 1,000 passes raises `ValueError` instead of returning a half-cleaned string. Each pass:
   1. **Delete invisible characters:** zero-width spaces and joiners, the BOM, soft hyphens, bidirectional marks (U+200E/F, U+202A–E, U+2066–9, U+061C) and C0 controls that are not whitespace. NFKC keeps all of these, and the tokenizer would cut a word at each one (`Sam<U+200E>sung` → `sam`, `sung`).
   2. **Map C1 controls through cp1252.** In ESCI, U+0080–U+009F are cp1252 bytes read as Latin-1: `Men\x92s` is "Men’s", `13.3\x94` is `13.3”`, `1971\x961982` is "1971–1982". The five bytes cp1252 leaves undefined are deleted.
   3. **Decode entities** if there is an `&`, with `_decode_entities`: `html.unescape`, except that a legacy entity without `;` that runs into a word stays text unless it is `&nbsp` or an accented letter. So `5G&LTE` stays (`html.unescape` gives `5G<E`), while `&nbspSize` is a space.
   4. **Strip known HTML tags** if there is a `<` (2.2).
   5. **NFKC** if the text is not ASCII.
3. Collapse whitespace to single spaces (`" ".join(s.split())`).

**Why a loop?** Each step can create work for another:
- **Unescaping reveals tags:** some rows hold escaped markup like `&lt;p&gt;`.
- **Escaping nests:** one US title escapes `&` nine times (`&amp;amp;amp;...`), and each pass peels one level.
- **NFKC creates markup:** it turns a full-width `＜br＞` into `<br>`.
- **Deleting an invisible character joins markup:** `<<U+200B>b>` becomes a tag and `&\xadamp;` an entity.

The loop runs until a fixpoint, so `clean_field(clean_field(x)) == clean_field(x)` for every input that converges, and the tests check that on thousands of random markup strings. The fast paths (`"&" in s`, `"<" in s`, `s.isascii()`) are C-speed checks, so a clean ASCII title costs one regex scan and one join.

**Why NFKC and not NFC?** Compatibility folding is what search wants: full-width `ｗｉｒｅｌｅｓｓ` becomes `wireless`, `™` becomes `TM`, `ﬁ` becomes `fi` and `½` becomes `1⁄2`. NFKC does not strip accents (`é` stays `é`). Accent folding happens only in the lexical layer (4.2), because the cross-encoder's tokenizer has its own normalizer.

### 2.2 Why a whitelist of tag names, and why "tag-shaped"

The obvious regex `<[^>]+>` deletes real text. US titles contain literal angle brackets: `Tamashii Nations - Aries Mu <Revival Ver.> [Saint Seiya]`, `Godzilla ... <Toho Blu-ray Masterpiece Selection>`. Bullets contain `< 5ms latency`. So a match is stripped only if both hold:
- **The name is a known HTML tag:** 74 names (44 block, 30 inline), from `a` to `wbr`, including MS Word's `o:p`.
- **The shape is a tag's:** bare (`<br>`, `</ b>`, `<br/>`, `< br >`) or with `name=value` attributes (`<p style="...">`).

The shape rule matters because `<I Love You>` starts with a real tag name (`i`) but has no `=`, so it survives. So does `a < b and c > d`.

### 2.3 Block tags vs inline tags

Tags are replaced the way a browser renders them:
- **Block tags** (`br`, `p`, `li`, `div`, `h1`–`h6`, `tr`, `td`, ...) become a line break.
- **Inline tags** (`b`, `i`, `strong`, `span`, `font`, `a`, `sup`, ...) become nothing.

So `<b>Size</b>: 10` reads `Size: 10`, not `Size : 10`. And `Color:<br>Red` reads `Color: Red`, not `Color:Red`. Comments and `<script>`/`<style>` blocks go entirely.

### 2.4 Bullets

<!-- text:begin bullets_newline (generated by `uv run esci text docs`; do not edit) -->
ESCI stores bullet points as newline-separated lines without final punctuation: 96.2% of the 1,037,078 non-null bullet fields contain a newline.
<!-- text:end bullets_newline -->

A plain whitespace collapse would run the lines together ("...less than 0.3 sones Precision engineered..."). `clean_bullets` cleans each line, drops empty ones, and adds a period to a line that does not already end in `. ! ? : ; ,`. The result reads as sentences, and its last character is punctuation.

### 2.5 The catalog cache

`product_frame()` reads `products_clean.parquet`, optionally only some columns. It **never builds the cache on its own**: a missing or stale cache raises, and only `uv run esci text cache` (or `product_frame(build=True)`) builds it. Before this rule, the first process that happened to call `product_frame()` rebuilt 450 MB in about a minute while other processes might be reading the file, and tests that read the parquet directly saw stale text.

The sidecar JSON records the source's sha256 and `cleaning_fingerprint()`: a hash of `CLEAN_VERSION`, the Unicode version, the HTML entity table, the tag lists, the regexes and the source code of every cleaning function. Any change to the cleaning code, even a forgotten version bump, makes the cache stale. `catalog_cache_status()` reports freshness without building, and `catalog_cache_status()["key"]` is what a downstream artifact (a bm25s index, an embedding table) should record: when the key changes, rebuild that artifact too, because text normalization is part of the model version. Both files are written through a `.part` file and a rename, so a killed build never leaves a half-written cache, and a missing or unreadable sidecar counts as stale.

Version history: 1 (first build), 2 (entities that run into a word stay text; invisible characters deleted inside the loop; the sha256 key), 3 (C1 controls, bidi marks, numpy NaN, the fixpoint guard). Nothing in the repo was built on versions 1 or 2.

<!-- text:begin catalog_table (generated by `uv run esci text docs`; do not edit) -->
Facts behind these choices (1,215,854 US products, `results/text_catalog.json`, cleaning version 3). A step column counts the rows that step changed, as the cleaner records them:

| Field | Null | Invisible | C1 | Entities | Tags | NFKC | Keep a literal `<` | Empty after cleaning |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| title | 0 | 517 | 110 | 200 | 6 | 15,756 | 54 | 0 |
| brand | 72,335 | 24 | 0 | 73 | 1 | 173 | 4 | 72,335 |
| color | 406,104 | 49 | 0 | 48 | 11 | 553 | 2 | 406,104 |
| bullets | 178,776 | 2,066 | 150 | 7,413 | 4,045 | 68,178 | 977 | 178,776 |
| description | 569,792 | 1,358 | 419 | 4,618 | 360,541 | 98,010 | 2,867 | 569,905 |

113 descriptions are empty after cleaning although not null: 3 hold only whitespace, the rest only markup or invisible characters. The cache builds in 57.4 s on one process and takes 452.8 MB.
<!-- text:end catalog_table -->

## 3. The document template

```
t     Title.
tbc   Title. Brand: X. Color: Y.                 <- cross-encoder default (plan 2.4)
tbcb  Title. Brand: X. Color: Y. Bullets: ...    <- ablation 4
tbcd  Title. Brand: X. Color: Y. Description: ...
```

Rules:
- **Fixed order and labels.** The title is unlabeled; the other fields use `Brand: `, `Color: `, `Bullets: ` and `Description: `.
- **Every field of the template must be a key.** Pass `None` or `""` for an empty field. A missing key raises `KeyError`, as a missing column does in the bulk path, so a serving dict keyed `product_brand` fails loudly instead of silently dropping the brand from the model input.
- **An empty field is skipped whole, label included.** The model never sees `Brand: .`. A dangling label would be a token pattern meaning "missing", and its frequency would differ between the judged training products and the catalog the server ranks.
- **Each segment ends in exactly one closing mark.** A period is added unless the segment already ends in `. ! ? : ; ,`, so "Acme Inc." never becomes "Acme Inc..".
- **Segments are joined with one space.**

**Why labels at all?** Brand and color are short, and unlabeled they are ambiguous: "Black" next to a title could be part of the name. A label costs 2–3 tokens per field.

**Why tbc as the default?** It adds the two fields shoppers constrain most often (brand, color) at a few tokens each. Bullets and descriptions cost hundreds of tokens (the audit measured p50 131 and 203 MiniLM tokens on raw judged fields), so they are an ablation, not the default.

<!-- text:begin tbc_lengths (generated by `uv run esci text docs`; do not edit) -->
On the catalog, the tbc string has p50 131, p90 216 and p99 243 characters. In the cross-encoder's tokens (cross-encoder/ms-marco-MiniLM-L6-v2; [CLS] query [SEP] document [SEP]; all 419,653 judged train+dev pairs), the tbc pair has p50 44, p90 64 and p99 81: 9.2% of pairs exceed 64 tokens and 0.01% exceed 128.
<!-- text:end tbc_lengths -->

The audit's pair-length table (`results/audit.json`, `title_brand_color`) joins the raw title, brand and color with spaces, without the labels and periods this template adds, so it undercounts what the model reads. Use the token numbers above when you set `max_len`.

**Byte-for-byte agreement.** `doc_text` (one product, used at serving time) and `doc_text_expr` (a polars expression, used for 1.2M products at indexing time) implement the same rules. `pl.concat_str(..., ignore_nulls=True)` skips the null segments. An all-empty row yields `""`, not null. The tests compare both paths on synthetic edge cases (empty title, closers, `None`, Unicode, labels on and off) and on real catalog rows: the whole catalog for `tbc`, plus samples for every template. If someone edits one path and not the other, CI fails.

## 4. Lexical tokens

### 4.1 Pipeline

```
tokenize:          clean_field -> lexical_normalize -> findall [^\W_]+ -> drop STOPWORDS -> stem
lexical_normalize: NFKC -> lowercase -> strip Latin diacritics -> w/o -> without, w/ -> with
                   -> 55" -> 55 inch, 5'5" -> 5 ft 5 inch, 6' -> 6 ft -> drop in-word apostrophes
                   -> split letters from digits -> unit words after a number to one spelling
```

### 4.2 Each step and why

<!-- text:begin lexical_table (generated by `uv run esci text docs`; do not edit) -->
| Step | Example | Why (data: `results/text_catalog.json`) |
|---|---|---|
| Clean first | `&#34;bed swing&#34;` → `"bed swing"` | Raw queries carry entities and invisible characters, so `tokenize` runs `clean_field` first, as every query helper does. Catalog text is already clean, and the pass changes nothing there |
| NFKC, lowercase | `ＵＳＢ` → `usb` | Full-width and compatibility forms |
| Strip Latin diacritics (NFKD, drop U+0300–U+036F, NFC) | `Pokémon` → `pokemon` | 7,674 titles (0.63%) carry diacritics; shoppers type without accents. Only the Latin/Greek/Cyrillic combining block is dropped, so other scripts are not mangled |
| `w/o`, `w/` | `case w/o lid` → `case without lid`; `w/ o-ring` → `with o-ring` | Seller shorthand. Without it `w/o` would be two junk tokens, `w` and `o` |
| Inch and foot marks after a number | `55" TV` → `55 inch tv`; `5'5"` → `5 ft 5 inch`; `90's` is not feet | 93,786 titles (7.71%) put an inch mark after a number, 989 write feet and inches, and 773 glue a foot mark to a dimension (`10'x10'`). The foot rule refuses a mark followed by a letter, so `90's` is not read as 90 feet |
| Drop apostrophes inside words | `men's` → `mens` → stem `men` | Shoppers type "mens", "levis". Without this, `men's` would leave a stray `s` token in most apparel titles |
| Split letters from digits | `32oz` → `32 oz` | 157,786 titles (12.98%) glue a number to a unit, and so do 316 of the 20,888 train+dev queries; 289,343 titles (23.80%) have a digit directly followed by a letter (`32oz`, `4k`, `1st`, `90s`, `B07...`), every place the split acts. Both sides are split the same way |
| Unit spellings after a number | `5 lbs` = `5 pounds` = `5lb` → `5 lb` | Snowball leaves `lbs` alone (no vowel), so "5 lb" and "5 lbs" would never meet. `in` is mapped only when no number or number word follows, so "2 in 1" and "3 in one" survive |
| `[^\W_]+` | `usb-c` → `usb`, `c` | Unlike bm25s's default `\w\w+`, single characters stay. "2 pack", "size 6", "vitamin d" and "usb c" carry meaning |
| Stopwords, then stem | `the bar with no nuts` → `bar nut` | See 4.3 and 4.4 |
<!-- text:end lexical_table -->

### 4.3 Stopwords: bm25s's list, and what it does to negation

`STOPWORDS` is `bm25s.stopwords.STOPWORDS_EN`: 33 words, the Lucene English stop set, even though bm25s's comment cites NLTK. It is copied into the module so importing `text` does not import bm25s (0.6 s), and `test_stopwords_are_bm25s_english_list` pins the copy. Using the same list means a bm25s index built with `stopwords="en"` and our query tokens agree.

The list contains `no`, `not` and `with`, but not `without`. So BM25 sees "energy bar without nuts" as `energi bar without nut`. It rewards nut bars, and keeping `not` would not help: a bag of words cannot represent scope. That is deliberate. Negation is handled structurally, by `negations()` plus a document-side check (section 5), which the LTR model or a penalty can use. Say this before the interviewer does.

### 4.4 Why stopwords are removed before stemming

That is bm25s's order (`bm25s.tokenize` filters the lowercased token, then stems unique tokens), and matching it is what lets the bm25s agreement tests hold. The order matters only when a stem collides with a stopword, which this list makes rare.

### 4.5 Stemming

Snowball English (Porter2) via PyStemmer 3.1.0, in C. `stem()` has a 262,144-entry LRU cache for single queries, and `tokenize_many` keeps a per-batch dict.

Know its failures:
- `knives` → `knive` but `knife` → `knife`: irregular plurals do not meet.
- `batteries` → `batteri`.
- `smartphones` → `smartphon`.

Stems are only compared with other stems, so ugly stems are harmless. Mismatched stems are not.

### 4.6 Agreement with bm25s

For any text,

```
tokenize_many(texts) == bm25s.tokenize([lexical_normalize(clean_field(t)) for t in texts],
                                       token_pattern=TOKEN_PATTERN, stopwords="en",
                                       stemmer=Stemmer.Stemmer("english"), return_ids=False)
```

The tests check it on hand-picked texts, on thousands of random strings over a wide Unicode pool, and on every train and dev query plus 20,000 catalog documents. On catalog text, which is already clean, `clean_field(t) == t`, so a BM25 index may also pass `lexical_normalize(t)` straight to bm25s.

### 4.7 Throughput

<!-- text:begin throughput (generated by `uv run esci text docs`; do not edit) -->
`tokenize_many` cuts 200,000 tbc strings (labels off) in 5.47 s on one process, about 33 s for the catalog, at 19.0 tokens per document (agent-run 2026-10-28 on DONG, `clean_field` pass included).
<!-- text:end throughput -->

## 5. Query understanding

### 5.1 Why the hard segment is a rule on the query

The plan's online metric is purchases per session on hard-segment queries. An A/B test can only read a segment that both arms compute identically from what the server sees: the query string. Labels don't exist online, and ESCI's `source` column is how the queries were sampled, not something production traffic carries. So `query_slices` is a pure function of the query text: no label, no source, no model.

**What was fit where.** Version 1 of the rules was written on train query text and frozen before any dev query was read; it was then judged on dev. Every later change was triggered by dev queries, judged dev pairs, catalog text or a reviewer's synthetic case (5.3). So **the rules are tuned on dev**: dev counts and the dev precision estimate are in-sample for the rules, and only test is clean. The length threshold was chosen on dev. Test query text is only counted (`slice_table("test")` reads the candidates file, which holds no labels).

### 5.2 The negation parser

The parser works on `lexical_normalize(clean_field(query))` tokens, with punctuation kept as boundary tokens (`&` reads as "and", `/` as "or"). It finds cues and, for each, a scope.

| Cue | Scope |
|---|---|
| `without`, `except`, `excluding`, `minus`, `sans`, `free of` / `free from` | Up to 2 content words after the cue ("without answering machine"), skipping a leading article ("without the shell") |
| `no`, `not`, `non` | 1 content word ("no calorie snacks" → `calorie`). For `no`, two when a participle closes the phrase ("no box spring needed") |
| `X free`, `X-free` | The word before `free`, extended over `and` / `or` / `&` lists ("dairy and gluten free"). A comma joins only inside an "A, B and C" list |
| `X not included` | The word before `not` |

A scope ends at punctuation, a number, another cue, or any `_NOT_CONTENT` word: function words, degree words, audience words ("men", "kids"), participles ("added", "included") and measure words ("qty", "pack", "pieces", "queen"). Coordination splits a scope into separate negations: "without chicken or beef" excludes `chicken` and `beef`.

Three trimming rules (`_head`) cover the cases where a scope over-reaches:
- **Premodifier:** more content words than the cap means the cue phrase modifies the product noun. "no heat fireplace insert" negates `heat` only.
- **Plural head:** a plural first word is the head, because English noun premodifiers are singular ("pencil holder", never "pencils holder"). "desk chair without wheels cheap" negates `wheels`, not `wheels cheap`.
- **Trailing attribute:** a colour, size or price word after the first word is another constraint, not part of the excluded thing. "coffee mug without lid black" negates `lid`; "stickers without white outline" keeps both words, because the attribute leads.

`negated_terms` returns one string per negated phrase ("answering machine", "vitamin a"), so each term can go straight into `mentions_term`. "vitamin" plus a single letter is kept together: in "without vitamin a" the `a` is a name, not an article.

### 5.3 The traps, the rules, and every change after the freeze

Most of ESCI's `negations` source is not product exclusions at all. Amazon sampled any query containing "without" or "not" (every query in that source contains one of them, in all three splits), and that catches book titles and slogans.

| Trap | Example | Rule |
|---|---|---|
| Sentential "not" (titles, slogans) | "i'm not special", "birds are not real", "do not disturb sign" | `_sentential_not`. Reject when "not" opens the query, follows an auxiliary, a pronoun or a word like `of`/`but`/`believe`, or precedes a function word, degree word, number or gerund. Allow a relative clause: "cell phones that are not smartphones" |
| Sentential "no" | "hate has no home here yard sign", "i have no idea what im doing mug" | `_NO_AFTER`: reject "no" after an auxiliary or a pronoun, except the nouns "can" ("trash can no lid") and "one" |
| Slogans on merchandise | "proud not loud shirt", "george not found hoodie", "mask not required sign" | `_MERCH`. A "not" (also "X not required/included"), "except", or leading "no" in a query naming a shirt, hoodie, hat, sticker, sign, canvas, book, mug, tumbler or similar is rejected, unless the merch word is itself the negated word ("strips not stickers"). A non-leading "no" is kept: "polo shirts for men no pocket" excludes the pocket |
| Pronoun objects | "can't live without it", "nothing about us without us" | A scope starting with a pronoun is rejected |
| Names | "no-show socks", "No Fear", "no man's sky" | `_NO_TRAPS` |
| "No." as a number | "no. 2 pencils", "no 10 nail brush" | A `.` boundary or a following number ends the cue |
| Price "free" | "kindle books free", "free shipping", "free for kindle" | `_FREE_TRAPS` for the word before "free"; `_FREE_COMPOUNDS` and "for" after it |
| Compound "free" | "hands free", "free standing mirror", "hair free part", "free people dress" | Same two lists |
| Indifference | "gazebo with or without screen", "with/without" | `_indifferent`, on the query side and the document side |
| O-rings | "faucet cartridge w/ o-ring" | `_W_OUT` does not read "w/ o-ring" or "w/o-rings" as "without ring" |
| Degree "not" | "lashes not too long", "not sure" | `_DEGREE` |
| Fused or other cues | "nonstick", "zero sugar", "anti fog" | Not parsed. "zero" and "anti" would catch "zero turn mower", "zero gravity chair" and "anti theft" |

**Every change after the freeze**, in order, with what triggered it. A change triggered by dev text means the dev numbers after it are in-sample.

| # | Change | Trigger | Effect on slice flags |
|---:|---|---|---|
| 1 | Bed sizes (`twin`, `queen`, `king`) end a scope | A partial in the 70-query dev judging of version 1 (dev "bed frame without headboard queen") | None (terms only) |
| 2 | "no X Y needed" negates both words | A partial in the same judging (dev "full bed frame no box spring needed") | None |
| 3 | A postposed "X not required/included" in a merch query is a slogan | Review 1: dev "mask not required sign" | dev negation 323 → 322 |
| 4 | `piece` leaves `_MEASURE` (it ends compound nouns) | Review 1: dev "face shield without nose piece" | None |
| 5 | Document side: "non" negates one word | Review 1: 15 judged dev pairs, e.g. "trail mix without almonds" vs "Non-GMO Cashew Almond Pistachio Blend" | Metric only |
| 6 | Document side: a "free" list needs a conjunction | Review 1: 5 judged dev pairs, e.g. "energy drinks without caffeine" vs "...300mg Caffeine, Zero Calories, Sugar Free Energy Drink" | Metric only |
| 7 | Document side: "except for X"; template labels ("Brand:") are not mentions | Review 1: synthetic cases | Metric only |
| 8 | number_unit: hyphenated forms (`18-cup`, `1-inch`, `3-pack`) | Review 1: dev "brita extra large 18-cup bpa free filtered water dispenser", "1-inch couplings without stops"; train | number_unit up on every split |
| 9 | number_unit: hp, horsepower, cu ft, cubic feet, carats, a trailing `$`, microns, gsm, weeks | Review 1: dev queries ("25 hp evinrude coil", "lg 0.9 cu ft microwave", "75 carat diamond rings", "10$ gift card", "600 gsm towel set", ...) | number_unit up |
| 10 | "3 in one" is not inches; feet-inches (`5'5"`), `’’` inch marks, `10'x10'` | Review 1: train "baby 3 in one car seat", catalog titles | number_unit (small), tokens |
| 11 | Cleaning version 2 | Review 1: catalog rows ("5G&LTE"), synthetic markup | Catalog text |
| 12 | "no" after an auxiliary or pronoun is a sentence (`_NO_AFTER`) | Review 2: dev "hate has no home here yard sign" | dev negation −1 |
| 13 | `_MERCH` gains hoodie(s), sweatshirt(s), hat(s), cap(s), canvas, tumbler(s) | Review 2: dev "george not found hoodie", train "'love not perfect inspirational family' canvas" | dev negation −1; train −2 (also "hat not hate tags", a slogan) |
| 14 | A trailing colour, size or price word leaves the term | Review 2: train "02cool water bottle mist and sip without lid purple", "siringes medical without needle large" | None (3 train terms) |
| 15 | "w/ o-ring" is "with o-ring" | Review 2: synthetic; 9 catalog rows | Tokens |
| 16 | Document side: "X is/are not included", "X - not included", "X: not included", "X are sold separately" | Review 2: 11 judged dev pairs in the bullets ablation ("disposable coffee cups without lids", "thank you note cards without envelopes") | Metric only |
| 17 | Document side: "with or without X" offers both | Review 2: dev pairs "rc drone without camera" vs "...Drone with/without Camera...", "mug without handle" | Metric only |
| 18 | number_unit: `tablets` only in the plural | Review 2: dev "hd fire 8 tablet"; train: all 6 singular uses are devices | number_unit down |
| 19 | number_unit: glued `xl` sizes take one digit | Review 2: dev "902xl ink cartridges for hp printers", "pgi-280xl"; train "hp 63xl ink cartridges black and color" | number_unit down |
| 20 | number_unit: no glued `a` | Review 2: dev "2a apparel". In train and dev, 9 queries glue "a" to a number: 1 means amps ("30a dpst relay"), 3 or 4 are sizes, 4 are models or names ("134a refrigerant", "mi 7a") | number_unit down |
| 21 | number_unit: "N yard sign(s)" are lawn signs | Review 2: dev "happy sweet 16 yard signs with stakes" (train has the same query) | number_unit down |
| 22 | number_unit: tsp, tbsp, teaspoons, tablespoons, sq ft, square feet, wh, kt; a spaced `g` after two digits; a spaced `k` before a word | Review 2: dev "1 1/2 tablespoon"; train "1 tsp of grenetine without sweetener", "10 k gold earrings for women"; synthetic | number_unit up |
| 23 | number_unit: a number glued after a word of four or more letters is split off | Review 2: dev "diy crystal mold set with159 pcs kit", "fifth wheel to gooseneck adapter12”" | number_unit up |
| 24 | `tokenize` cleans its input | Review 2: 3 train+dev queries carry entities | Tokens |
| 25 | Cleaning version 3 | Review 2: catalog (C1 controls in 110 titles, bidi marks in 18), synthetic | Catalog text |

Changes 12–25 together moved the counts: train negation 1,134 → 1,132, dev 322 → 320; number_unit train 1,573 → 1,559, dev 394 → 393 (test was counted, not tuned on).

**Known limits (strict xfails in the tests).**
- A book or song title shaped like a constraint ("night without end", "a world without work") is indistinguishable from "lamp without shade" by any lexical rule. A knowledge base of titles would catch them, but sellers also echo constraints into product titles ("Office Chair Without Wheels"), so a catalog-title lookup would reject real constraints too. This is the dominant error class.
- Two model numbers still count as quantities: "husqvarna 322l" (in train and dev, 5 of 7 queries with a glued `l` are volumes or lengths: "110l laundry hamper", "trash can kitchen 30l") and "saints row 3 pc" (6 of 7 "N pc" queries count pieces).

### 5.4 The document side: `mentions_term`

The plan's negation metric asks whether the top-1 product "contains the negated term". Naive substring matching fails on the very products that satisfy the constraint, because they advertise it: "Gluten-Free Bread" contains "gluten". So `mentions_term(doc, term)` parses the document with the same tokens and marks positions that sit inside the document's own negations:
- a prefix cue up to four tokens back in the same clause: "no artificial colors or flavors", "free of gluten", "except for dolls". A comma, a preposition other than `of`, or `but` ends the clause. "non" reaches one word, as on the query side ("Non-GMO Cashew Almond Blend" lists almonds), and "with or without camera" is no negation at all;
- a following `free`, including "Gluten, Dairy & Soy Free" lists, but only when the list is closed by "and"/"or" (in "Mixed Nuts, Salted, Gluten-Free" only the gluten is absent), and not "free shipping";
- "X not included" and "X sold separately", also with a copula or punctuation between: "Battery (Not Included)", "Batteries are not included", "Batteries - Not Included", "Lids are sold separately".

The template's own labels ("Brand:", "Color:") are not words of the product. A term counts as mentioned when its stems appear as a contiguous run, with no position negated. Contiguity matters: "vitamin a" must not match "multivitamin with vitamin D and a zinc boost".

### 5.5 The violation metric

`negation_violated(query, doc)` is true when the document mentions any checkable negated term. `checkable_terms` drops a term the query itself uses outside the negation ("guitar starter kit without guitar", "cup holder for car without cup"): every relevant product mentions such a word, so a lexical check would call each match a violation.

**The denominator is fixed in one place.** The slice's error is the share of *scored* negation queries, those with at least one checkable term (`slice_table(split)["negation_checkable"]`), whose top-1 product violates. A query without a checkable term can never violate; it is reported as a count and never scored. `negation_violations(run, split)` computes it for a train or dev run (tie-aware, through `evaluator.evaluate_flags`), and `negation_metric_report` uses the same denominator. Earlier drafts of this guide averaged over every negation query, which mixed in queries that can never violate.

**Test is sealed even though it needs no labels.** A system's test violation rate is a pre-registered outcome (plan 2.5, "A, dev then test"; plan 2.6, the targeted fix on its own slice), but it needs only test query text (allowed) and product text, so `runs.labels` would never stop it. `negation_violations` therefore refuses test, and `sealed_negation_violations(run_file)` computes it only when the access ledger already holds a family read whose `run_files` list that file with its current sha256. `sealing.open_test_qrels("family1", run_files=(...))` writes that line, so the rate exists only inside the ledgered read. The pre-registration must say so (`docs/fragments/slices.md` has the text).

<!-- text:begin guide_metric (generated by `uv run esci text docs`; do not edit) -->
Validation on dev (320 negation queries, 308 of them scored; 9,407 scored judged pairs; title + brand + color text):

| Candidate | Pairs | E | S | C | I |
|---|---:|---:|---:|---:|---:|
| mentions a negated term | 3,209 | 24.6% | 37.7% | 2.6% | 35.0% |
| does not | 6,198 | 49.2% | 24.7% | 2.9% | 23.2% |

A random top-1 violates on 32.5% of the 308 scored queries. A ranking that is perfect on the ESCI labels violates on 3.6% to 62.0% of them, depending only on how it orders candidates that share a label (23.3% on average over those orders).
<!-- text:end guide_metric -->

Reading the Exact-labeled violators shows why the label-perfect range is so wide: most are real violations that the annotators labeled Exact anyway:
- a drone with a camera for "rc drone without camera";
- a pot with drainage holes for "plant pot without drainage hole";
- a DVD player with HDMI for "dvd player without hdmi".

Three consequences follow:
1. nDCG on ESCI labels barely registers a negation fix.
2. A model trained only on the labels gets little pressure to learn negation.
3. The slice must be measured with this metric, as the plan says.

<!-- text:begin ablation (generated by `uv run esci text docs`; do not edit) -->
Compute it on the default `tbc` text. Adding bullets raises the flagged share to 47.9% of scored pairs (from 34.1%) and shrinks the Exact gap between violating and clean candidates (31.3% vs 49.6%, against 24.6% vs 49.2% on tbc); adding the description gives 41.1% (29.3% vs 48.9%). Long text mentions the term in other senses.
<!-- text:end ablation -->

What the metric cannot see:
- **Semantics:** "peanut" is not the stem "nut" (strict xfail), and wheat bread contains gluten without saying so.
- **Phrasing:** "Passage Lock" names a knob without a lock.
- **Negation forms outside the cue set:** "less", "anti", or a negation more than four tokens away.
- **Two-word terms whose words never sit together in a title:** "needle sterile" (train) still reaches the denominator and can never violate.

### 5.6 Number and unit

`has_number_unit` first splits a number off a word of four or more letters ("with159 pcs" → "with 159 pcs"; shorter letter runs are model prefixes: "ps4", "x100v", "a35w"), then matches:
- a number followed by a unit, also across a hyphen (`10 ft`, `32 oz`, `64gb`, `2 pack`, `12-pack`, `700 mah`, `1 tsp`, `1000 sq ft`, `25 hp`, `0.9 cu ft`, `100wh`, `14kt`);
- a glued single letter (`4k`, `1080p`, `12v`, `100w`, `2l`, `3t`, `2x`) and one-digit `xl` sizes (`2xl`–`7xl`);
- grams only with at least two digits (`100g`, `500 g`), so the networks `4g` and `5g` don't count; a spaced `k` before a word (`10 k gold`);
- percent, degree, inch and foot marks;
- dimensions (`16x20`, `24 x 24`), prices (`$25`, `25$`), sizes (`size 9`), ages (`ages 6-8`) and "pack of 6".

Deliberately excluded:
- **bare model numbers** (`iphone 11`, `ps4`, `galaxy s9`, `hd fire 8 tablet`): they name an entity, not a quantity;
- **`3m`**: 3M the brand is far more common in queries than 3 meters;
- **glued `a`**, and `xl` after two or more digits (`63xl`, `902xl` ink cartridges);
- **`4 in 1`, `3 in one`, `1 a day`, `5th wheel`, `90's`, "sweet 16 yard signs".**

<!-- text:begin nu_share (generated by `uv run esci text docs`; do not edit) -->
Shares of queries: train 9.27%, dev 9.66%, test 8.61%.
<!-- text:end nu_share -->

### 5.7 Long queries: deriving N

Word count is `n_tokens`: whitespace tokens that hold a letter or digit, so a lone dash is not a word. A query is phrased (`phrased()`) when it holds a function word that is not a negation cue: "jacket without a hood that is slim" is phrased, "mens black jacket xl" is keywords. On dev:

<!-- text:begin long_rule (generated by `uv run esci text docs`; do not edit) -->
| Words | Queries | Share with ≥ this many | Share containing a function word |
|---:|---:|---:|---:|
| 4 | 1,013 | 54.3% | 30.6% |
| 5 | 619 | 29.4% | 47.7% |
| 6 | 313 | 14.2% | 64.9% |
| 7 | 136 | 6.5% | 66.9% |

N = ceil(dev 90th percentile, numpy linear) = 6.0 → **6**. From 6 words on, 68.5% of dev queries are phrased (`phrased()`), against 20.2% of shorter ones. The slice has 1,240 test queries, against the plan's ~400–550.
<!-- text:end long_rule -->

`LONG_MIN_TOKENS` is a constant, so serving never recomputes it. `slices_report` re-derives the quantile and records it next to the constant.

## 6. Measured numbers

<!-- text:begin measured (generated by `uv run esci text docs`; do not edit) -->
| Quantity | train | dev | test |
|---|---:|---:|---:|
| queries | 16,820 | 4,068 | 8,956 |
| negation | 1,132 (6.73%) | 320 (7.87%) | 633 (7.07%) |
| number_unit | 1,559 (9.27%) | 393 (9.66%) | 771 (8.61%) |
| long (≥6 words) | 2,365 (14.06%) | 577 (14.18%) | 1,240 (13.85%) |
| hard | 3,948 (23.47%) | 1,006 (24.73%) | 2,076 (23.18%) |
| negation queries the metric scores | 1,109 | 308 | 617 |
| ESCI `negations` queries flagged | 1,028 / 1,295 | 287 / 334 | 582 / 689 |

Negation parser on dev:
- **Precision, current parser:** on a fresh draw of 100 flagged dev queries, 84 correct, 3 partial and 13 wrong: 0.84 (Wilson 95% CI 0.76–0.90) strict and 0.87 (0.79–0.92) counting partials. Errors by kind: title, slogan or name 10, typo read as a cue 3. The rules were tuned on dev (5.3), so this estimate is optimistic.
- **Precision, version 1** (frozen on train, judged before any dev tuning): 0.80 (Wilson 95% CI 0.63–0.90) strict on its draw of 30.
- **Recall:** of the 47 ESCI `negations` dev queries it rejects, 4 are real exclusions; 43 are titles, slogans, names and sentences.
- **Speed:** `query_slices` takes 0.251 s for 16,820 train queries, about 15 µs a query.
<!-- text:end measured -->

Historical, not reproducible: the first dev judging of version 1 also covered 70 more queries (64 correct, 2 partial, 4 wrong), which were never recorded by query id. Its two partials triggered changes 1 and 2, so those 70 queries are part of the dev data the rules were tuned on.

## 7. Edge cases

| Input | Result | Why |
|---|---|---|
| `None`, `float("nan")`, `np.float32("nan")`, `""` | `""`, `[]`, all slices false | One empty value everywhere |
| `"Black &" + "amp;" * 13 + " Decker"` | `Black & Decker` | Fixpoint loop: each pass peels one level |
| A string that never reaches a fixpoint in 1,000 passes | `ValueError` | Never return a half-cleaned string |
| `Men\x92s` (a C1 control) | `Men’s` → tokens `men` | cp1252 mojibake mapped back |
| `Sam<U+200E>sung` (a left-to-right mark inside) | `Samsung` | Bidi marks are invisible characters |
| A description that is only markup | `""` | See the catalog table (2.5) |
| `<Revival Ver.>`, `a < b and c > d` | kept | Not tag-shaped |
| `a＜br＞b` | `a b` | NFKC makes the tag, the next pass strips it |
| `doc_text({}, "tbcb")` | `KeyError` | Every template field must be a key; pass `None` for an empty one |
| `doc_text({"title": "Mug", "brand": None, "color": "Red", "description": None}, "tbcd")` | `Mug. Color: Red.` | No dangling labels; the bulk path gives the same |
| Unknown template | `KeyError` | Fail loudly, never fall back silently |
| `2-in-1 laptop` | `2 1 laptop` | "in" before a number is not inches, and it is a stopword |
| `90's`, `6' ladder` | `90 s`; `6 ft ladder` | The foot rule needs a non-letter after the mark. In `90's` the apostrophe is then dropped and the letter split from the digits |
| `faucet cartridge w/ o-ring` | `with o-ring`, no negation | An O-ring, not "without ring" |
| Query with HTML entities (`&#34;bed swing without stand&#34;`) | negation `stand`; the same tokens as the unescaped text | Queries go through `clean_field`, in the query rules and in `tokenize` |
| `gazebo with or without screen`; a product "with/without Camera" | no negation; the camera counts as mentioned | Indifference, on both sides |
| `guitar starter kit without guitar` | term `guitar`, not checkable | Self-mention |
| `bike lights (batteries not included)` | `batteries` | Postposed participle |

## 8. How the code was checked

`tests/test_text.py` holds the module's own tests; `tests/test_text_review1.py` and `tests/test_text_review1b.py` hold the two reviews' tests, which now pass: each finding is fixed or kept as a strict xfail with its evidence, and the tests that compared a doc with hard-coded numbers now compare the generated doc with the code. Run `uv run pytest tests/test_text.py tests/test_text_review1.py tests/test_text_review1b.py`; the `data` tests need the prepared ESCI files and a fresh catalog cache.
- **Cleaning:** hand cases, idempotency on every case and on thousands of random markup strings, the pass guard, numpy NaN, C1 controls and bidi marks.
- **Templates:** template formatting, a missing key raising `KeyError`, and scalar against bulk on synthetic rows and on real catalog rows for all four templates, labels on and off.
- **Tokens:** tokenizer cases, bm25s stopword equality, and bm25s token agreement on hand-picked, random and real text.
- **Negation:** hand extractions and traps, document-side `mentions_term` cases (copula forms, "with/without", "non", "free" lists), randomized parser invariants, and the violation metric against a brute-force recomputation.
- **Number/unit:** positive and negative cases, model numbers, and recall on hyphenated and rare units in train and dev.
- **Slices and reports:** `results/slices.json` reproduces from the code; every generated block in this guide and in the fragment matches the results files; the judged precision draws are pinned by query id and their extracted terms still match the parser; the sealed test path refuses a run file no family read lists.
- **Known limits:** strict xfails for "night without end", "peanut" vs "nut", "husqvarna 322l" and "saints row 3 pc". If one is ever fixed, the suite says so.

`ruff check` passes on the module and its command.

## 9. Questions an interviewer will drill on

**1. "Why does the cross-encoder see 'Title. Brand: X. Color: Y.'? Why that exact string?"**
One function builds it for training and serving, so there is no skew; a polars twin builds it in bulk and a test pins the two byte for byte. Brand and color are what shoppers constrain, at a few tokens each, while bullets and descriptions cost hundreds and are an ablation. Empty fields drop with their label, so "missing" never becomes a token pattern, and a missing key raises instead of silently dropping a field.

**2. "BM25 drops 'no' and 'not'. Isn't that a bug for negation queries?"**
No. It is the standard Lucene set, shared with bm25s so the index and the queries agree. Keeping "not" would not help, because a bag of words has no scope: "not" would match "not" anywhere. Negation needs structure, so the parser extracts the negated term and a document-side check finds it outside the product's own negations. The result is a feature, or a penalty, for the ranker.

**3. "How do you know the negation parser works?"**
<!-- text:begin qa3 (generated by `uv run esci text docs`; do not edit) -->
- **Precision:** 0.84 (Wilson 95% CI 0.76–0.90) on a fresh draw of 100 dev queries it flags, judged by the agent. The rules were tuned on dev after version 1, so that is optimistic; version 1, frozen on train, scored 0.80 on its draw of 30.
- **Recall:** 85.9% against ESCI's own regex-sampled `negations` source, and 43 of the 47 rejects are titles, slogans, names or sentences.
- **Tests:** hand cases for every trap, randomized invariants, and the judged draws pinned by query id.
- **The error class:** titles and slogans shaped like constraints, which no lexical rule can separate.
<!-- text:end qa3 -->

**4. "Why rules instead of a dependency parser or an LLM?"**
Stage 0 has a 1 ms budget and the rules take tens of microseconds. Queries are not sentences ("shoes no laces men"), so a parser trained on sentences misreads them. An LLM breaks the CPU budget and the determinism the A/B trigger needs. With logs, I would train a small BIO scope tagger on queries pre-labeled by these rules and hand-corrected.

**5. "How do you keep 'Gluten-Free Bread' from counting as containing 'gluten'?"**
<!-- text:begin qa5 (generated by `uv run esci text docs`; do not edit) -->
The document side marks its own negations: "X free" lists, cues up to four tokens back in the same clause, "not included" and "sold separately" (also "are not included", "- not included"), and it ignores "with or without". It matches stems, needs a contiguous run for phrases, and skips terms the query itself uses outside the negation. On dev, violating candidates are 24.6% Exact against 49.2% for clean ones.
<!-- text:end qa5 -->

<!-- text:begin qa6 (generated by `uv run esci text docs`; do not edit) -->
**6. "A label-perfect ranking violates the negation on up to 62% of queries. Doesn't that undermine your metric?"**
It undermines nDCG, not the metric. Annotators often label a violating product Exact: a drone with a camera for "rc drone without camera". So nDCG barely sees a negation fix, which is why the plan measures the slice by violation rate. It is also why a model trained only on these labels will not learn negation, and why the targeted fix is a separate feature.
<!-- text:end qa6 -->

**7. "How did you choose N = 6 for 'long'?"**
<!-- text:begin qa7 (generated by `uv run esci text docs`; do not edit) -->
The dev 90th percentile of word count, which is 6.0. That covers 14.2% of dev; 65% of 6-word queries contain a function word, against 31% of 4-word ones. It gives 1,240 test queries, above the ~400–550 the slice's MDD needs. It was picked on dev and frozen as a constant.
<!-- text:end qa7 -->

**8. "Why split '32oz' into '32 oz'? Doesn't it break model numbers?"**
<!-- text:begin qa8 (generated by `uv run esci text docs`; do not edit) -->
13.0% of titles glue a number to a unit, and shoppers type it both ways. Both sides are split identically, so "ps4" still matches "ps4" as `ps` + `4`; the cost is a little BM25 specificity, because proximity is not scored. The lexical layer generates candidates and features, and the cross-encoder reads the template string.
<!-- text:end qa8 -->

**9. "Is the hard-segment trigger leak-free?"**
It reads only the query string: no labels, no `source`, no model. The same code runs in both arms. Test is touched only to count query text, which is not a label, and the slice's test metric is computable only inside the ledgered family read. The rules were written on train and then tuned on dev, so dev is in-sample for them; N was chosen on dev.

**10. "You strip HTML with regexes. Why not BeautifulSoup?"**
These are fragments, not documents. The failure that matters is deleting real text: `<Revival Ver.>` in a title, `< 5ms` in a bullet. A whitelist of names plus the tag-shape rule handles those explicitly, it is testable, and it cleans 1.2M products in about a minute with no extra dependency. A full HTML parser would treat `<Revival Ver.>` as an unknown tag and drop it.

## 10. Things not to say

<!-- text:begin dont (generated by `uv run esci text docs`; do not edit) -->
- **"The parser understands negation."** It is a lexical rule set with measured precision 0.84 on dev, tuned on dev. Say that, and name the title failure.
- **"85.9% recall"** without saying recall against what. It is agreement with ESCI's regex-sampled source, most of whose misses are titles.
- **A precision number with no denominator and no draw procedure.** Give n, the draw, the exclusions, and that the rules were tuned on dev after version 1.
<!-- text:end dont -->
- **"The precision is held out."** It is not: the rules were tuned on dev after version 1, and the fresh draw could not exclude the 70 unrecorded queries of the first judging.
- **"The negation fix improved nDCG"**, unless the number shows it. The labels often ignore negation, so expect the fix to show up in the violation rate first.
- **"NFKC removes accents."** It does not. Accent folding is a separate lexical step.
- **"BM25 handles negation because 'not' is a stopword."** Stopwords remove it. They do not handle it.
- **"Every model reads doc_text()."** The anchor reproductions (L2, L4) read the raw title on purpose.
