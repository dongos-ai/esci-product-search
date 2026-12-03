"""Tests for the L3 zero-shot cross-encoder scoring path. CPU only.

The default tests are synthetic: a stub scorer, a tiny randomly initialized BERT cross-encoder
with a 60-word vocabulary built in memory (no download), and for the job-level tests a tiny
prepared ESCI tree in a temporary ESCI_DATA. `-m data` adds checks on the real candidates, the
pinned tokenizers and an independent CPU recompute of the written run files; they load the pinned
models from the local Hugging Face cache and skip when it lacks them.
"""

import dataclasses
import functools
import hashlib
import json

import numpy as np
import polars as pl
import pytest

from esci_search import crossencoders, leakage, runs, text

SEP = crossencoders.SEPARATOR


def quiet(line: str) -> None:
    pass


def as_dict(scores: pl.DataFrame) -> dict:
    return {(q, p): s for q, p, s in scores.select("query_id", "product_id", "score").iter_rows()}


# ---------------------------------------------------------------- a stub scorer, no torch

MOUSE = "Wireless Mouse. Brand: Acme. Color: Black."
CABLE = "USB C Cable. Brand: Acme."

# Query 10 has two listings with the same document (A, B); product A also appears under query 20.
FRAME = pl.DataFrame(
    {
        "query_id": [10, 10, 10, 20, 20, 30, 30],
        "product_id": ["A", "B", "C", "A", "D", "E", "F"],
        "query": ["wireless mouse"] * 3 + ["usb c cable"] * 2 + ["gluten free bread"] * 2,
        "doc": [MOUSE, MOUSE, CABLE, MOUSE, CABLE, "Gluten Free Bread.", "Whole Wheat Bread."],
    }
)


def stub_logit(pair: str) -> float:
    """A fixed pseudo-logit per pair string, spread over [-10, 10]."""
    digest = hashlib.sha256(pair.encode()).digest()
    return (int.from_bytes(digest[:8], "big") / 2**64 - 0.5) * 20


class StubScorer:
    """Records each call. jitter > 0 nudges every logit by its position in the call, the way
    padding and kernel choice on a GPU nudge a pair's logit with its batch neighbours."""

    def __init__(self, jitter: float = 0.0):
        self.calls: list[list[str]] = []
        self.jitter = jitter

    def __call__(self, strings):
        self.calls.append(list(strings))
        logits = np.array([stub_logit(s) for s in strings], dtype=np.float32)
        return (logits + self.jitter * np.arange(len(strings), dtype=np.float32))[:, None]


def lowercase(strings: list[str]) -> list[str]:
    """A stand-in input key: an uncased model cannot tell "Mouse" from "mouse"."""
    return [s.lower() for s in strings]


def test_scores_align_with_query_and_product_ids():
    shuffled = FRAME.sample(fraction=1.0, shuffle=True, seed=0)
    out, stats = crossencoders.score_pairs(shuffled, StubScorer())
    got = as_dict(out)
    assert out.height == len(got) == FRAME.height
    for qid, pid, query, doc in FRAME.iter_rows():
        assert got[(qid, pid)] == pytest.approx(stub_logit(query + SEP + doc), abs=1e-5)
    # Row order is irrelevant: the original order gives bit-identical scores.
    original, _ = crossencoders.score_pairs(FRAME, StubScorer())
    assert as_dict(original) == got
    assert out["score"].dtype == pl.Float64
    assert (stats["n_rows"], stats["n_pair_strings"], stats["n_inputs"]) == (7, 6, 6)


def test_identical_inputs_tie_exactly_even_with_a_batch_sensitive_scorer():
    jittery = StubScorer(jitter=1e-3)
    same = jittery(["q" + SEP + "d", "q" + SEP + "d"])
    assert same[0, 0] != same[1, 0]  # the scorer really is batch-sensitive

    out, stats = crossencoders.score_pairs(FRAME, StubScorer(jitter=1e-3))
    got = as_dict(out)
    assert got[(10, "A")] == got[(10, "B")]  # exact tie, not approximately equal
    assert got[(10, "A")] != got[(10, "C")]
    assert (stats["tied_groups"], stats["tied_rows"]) == (1, 2)
    assert stats["tied_groups_with_different_docs"] == 0
    assert stats["tied_groups_with_different_inputs"] == 0


def test_pairs_that_are_one_model_input_are_scored_once_and_tie():
    frame = pl.DataFrame(
        {
            "query_id": [1, 1, 1],
            "product_id": ["a", "b", "c"],
            "query": ["mouse"] * 3,
            "doc": ["Wireless Mouse.", "WIRELESS MOUSE.", "Cable."],
        }
    )
    scorer = StubScorer(jitter=1e-3)
    out, stats = crossencoders.score_pairs(frame, scorer, input_key=lowercase)
    got = as_dict(out)
    assert got[(1, "a")] == got[(1, "b")] != got[(1, "c")]
    # One call, each input once, through its smallest string, longest first.
    assert scorer.calls == [["mouse" + SEP + "WIRELESS MOUSE.", "mouse" + SEP + "Cable."]]
    assert (stats["n_pair_strings"], stats["n_inputs"]) == (3, 2)
    assert stats["tied_groups_with_different_docs"] == 1
    assert stats["tied_groups_with_different_inputs"] == 0

    # Without the key the jittery scorer breaks the tie by a hair: the bug the key prevents.
    plain, _ = crossencoders.score_pairs(frame, StubScorer(jitter=1e-3))
    assert as_dict(plain)[(1, "a")] != as_dict(plain)[(1, "b")]


def test_a_tie_between_different_inputs_is_reported():
    """A genuine fp32 collision between two different inputs is a tie the stats must flag."""
    frame = FRAME.filter(pl.col("query_id") == 30)
    out, stats = crossencoders.score_pairs(frame, lambda strings: np.zeros((len(strings), 1)))
    assert out["score"].to_list() == [0.0, 0.0]
    assert stats["tied_groups_with_different_inputs"] == 1
    assert stats["tied_groups_with_different_inputs_examples"] == [
        {"query_id": 30, "product_ids": ["E", "F"]}
    ]


def test_inputs_are_scored_longest_first_and_the_budget_stops_cleanly():
    scorer = StubScorer()
    crossencoders.score_pairs(FRAME, scorer)
    lengths = [len(s) for s in scorer.calls[0]]
    assert lengths == sorted(lengths, reverse=True)
    assert len(scorer.calls[0]) == len(set(scorer.calls[0])) == 6
    assert crossencoders.score_pairs(FRAME, lambda strings: None) is None  # out of time


def test_attach_documents_builds_the_canonical_string_by_product_id():
    products = pl.DataFrame(
        {
            "product_id": ["p2", "p1", "p3"],
            "title": ["Gluten Free Bread", "Wireless Mouse", "Unused"],
            "brand": ["", "Acme", "X"],
            "color": ["White", "", ""],
        }
    )
    candidates = pl.DataFrame(
        {"query_id": [1, 2], "product_id": ["p1", "p2"], "query": ["mouse", "bread"]}
    )
    frame = crossencoders.attach_documents(candidates, products).sort("query_id")
    expected = [
        text.doc_text({"title": "Wireless Mouse", "brand": "Acme", "color": ""}, "tbc"),
        text.doc_text({"title": "Gluten Free Bread", "brand": "", "color": "White"}, "tbc"),
    ]
    assert (
        frame["doc"].to_list()
        == expected
        == [
            "Wireless Mouse. Brand: Acme.",
            "Gluten Free Bread. Color: White.",
        ]
    )
    assert frame["query"].to_list() == ["mouse", "bread"]

    missing = candidates.with_columns(pl.lit("p9").alias("product_id"))
    with pytest.raises(crossencoders.MismatchError, match="no product row"):
        crossencoders.attach_documents(missing, products)
    glued = candidates.with_columns(pl.lit("mouse" + SEP).alias("query"))
    with pytest.raises(crossencoders.MismatchError, match="separator"):
        crossencoders.attach_documents(glued, products)


def test_choose_max_length_takes_the_smallest_length_every_split_allows():
    def table(**shares):
        return {
            "splits": {
                split: {"share_over": {"128": s128, "256": s256, "512": 0.0}}
                for split, (s128, s256) in shares.items()
            }
        }

    assert crossencoders.choose_max_length(table(dev=(0.0, 0.0), test=(1e-4, 0.0))) == 128
    # One split over the threshold rules the length out, as test did for bge (1.05e-4).
    assert crossencoders.choose_max_length(table(dev=(7e-5, 0.0), test=(1.05e-4, 0.0))) == 256
    assert crossencoders.choose_max_length(table(dev=(1.0, 1.0), test=(0.0, 0.0))) == 512
    none = {"splits": {"dev": {"share_over": {"128": 1.0, "256": 1.0, "512": 1.0}}}}
    assert crossencoders.choose_max_length(none) is None


def test_model_specs_match_the_rung_definition():
    specs = crossencoders.CROSS_ENCODERS
    assert {k: (s.model_id, s.system) for k, s in specs.items()} == {
        "minilm-l6": ("cross-encoder/ms-marco-MiniLM-L6-v2", "L3-msmarco-minilm-l6"),
        "minilm-l12": ("cross-encoder/ms-marco-MiniLM-L12-v2", "L3-msmarco-minilm-l12"),
        "bge-m3": ("BAAI/bge-reranker-v2-m3", "L3-bge-reranker-v2-m3"),
    }
    assert {k: s.max_length for k, s in specs.items()} == {
        "minilm-l6": 128,
        "minilm-l12": 128,
        "bge-m3": 256,
    }
    for spec in specs.values():
        assert len(spec.revision) == 40 and int(spec.revision, 16) >= 0  # a full commit sha
        assert len(spec.weights_sha256) == 64 and int(spec.weights_sha256, 16) >= 0
        assert spec.matmul_precision in ("highest", "high")
        assert spec.max_length in crossencoders.MAX_LENGTHS
        recipe = spec.recipe()
        assert recipe["max_length"] == spec.max_length
        assert recipe["matmul_precision"] == spec.matmul_precision
        assert "'tbc'" in recipe["document"] and recipe["truncation"] == "longest_first"
        assert "pending" not in spec.max_length_note + spec.precision_note
    # The MiniLMs keep full fp32; the L12 is the very checkpoint L4 fine-tunes.
    from esci_search import finetune_l4

    assert specs["minilm-l12"].revision == finetune_l4.MODEL_REVISION
    assert specs["minilm-l6"].matmul_precision == specs["minilm-l12"].matmul_precision == "highest"


def test_the_sidecar_description_names_the_input_the_score_and_the_test_exposure():
    """Built from the spec. bge-reranker-v2-m3 postdates ESCI and its card doesn't attribute its
    training data to it, so it carries "possibly test-contaminated" (plan 2.3)."""
    specs = crossencoders.CROSS_ENCODERS
    for spec in specs.values():
        d = spec.description()
        assert spec.revision[:12] in d and f"max_length {spec.max_length}" in d
        assert "raw logit" in d and "no sigmoid" in d and "'tbc'" in d
    assert "possibly test-contaminated" in specs["bge-m3"].description()
    for key in ("minilm-l6", "minilm-l12"):
        assert "possibly test-contaminated" not in specs[key].description()
        assert "none possible" in specs[key].test_exposure


FAKE_FACTS = {
    "architecture": "BertForSequenceClassification",
    "parameters": 22_713_601,
    "attention": "sdpa",
    "float32_matmul_precision": "highest",
    "versions": {"torch": "2.14.1+cu130", "transformers": "5.21.0"},
}
GPU = {"kind": "cuda", "name": "NVIDIA GeForce RTX 5070 Ti"}
CATALOG = {"source_sha256": "a" * 64, "cleaning_sha256": "b" * 64}


def test_cache_salt_covers_every_setting_that_can_move_logit_bits():
    spec = crossencoders.CROSS_ENCODERS["minilm-l6"]
    base = crossencoders.cache_salt(spec, CATALOG, FAKE_FACTS, GPU, 256)
    variants = {
        "model": crossencoders.cache_salt(
            crossencoders.CROSS_ENCODERS["minilm-l12"], CATALOG, FAKE_FACTS, GPU, 256
        ),
        "max_length": crossencoders.cache_salt(
            dataclasses.replace(spec, max_length=256), CATALOG, FAKE_FACTS, GPU, 256
        ),
        "precision": crossencoders.cache_salt(
            dataclasses.replace(spec, matmul_precision="high"), CATALOG, FAKE_FACTS, GPU, 256
        ),
        "catalog": crossencoders.cache_salt(
            spec, {**CATALOG, "cleaning_sha256": "c" * 64}, FAKE_FACTS, GPU, 256
        ),
        "attention": crossencoders.cache_salt(
            spec, CATALOG, {**FAKE_FACTS, "attention": "eager"}, GPU, 256
        ),
        "batch size": crossencoders.cache_salt(spec, CATALOG, FAKE_FACTS, GPU, 128),
        "device": crossencoders.cache_salt(
            spec, CATALOG, FAKE_FACTS, {"kind": "cpu", "name": "x86", "torch_threads": 8}, 256
        ),
    }
    assert base not in variants.values() and len(set(variants.values())) == len(variants)


# --------------------------------------------------- a tiny real cross-encoder on the CPU

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ":", ","]
WORDS = """brand color wireless mouse mice usb c cable to gluten free sandwich bread whole wheat
acme black white grey red blue energy bar without nuts with peanut chocolate charging ft long
short pack of two three logitech logi x alpha beta gamma delta kitchen towel paper cotton soft
large small"""
VOCAB = SPECIAL + WORDS.split()


@functools.cache
def tiny_model():
    """A 2-layer BERT cross-encoder with random weights and an uncased in-memory tokenizer."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    tokenizer = transformers.BertTokenizer(
        vocab={w: i for i, w in enumerate(VOCAB)}, do_lower_case=True
    )
    torch.manual_seed(0)
    config = transformers.BertConfig(
        vocab_size=len(VOCAB),
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=1,
    )
    model = transformers.BertForSequenceClassification(config).eval()
    with torch.no_grad():  # logits of a few units around -2, like a trained head's
        model.classifier.weight.mul_(2000.0)
        model.classifier.bias.fill_(-2.0)
    return model, tokenizer


def direct_logit(model, tokenizer, query: str, doc: str, max_length: int) -> float:
    import torch

    features = tokenizer(
        [query], [doc], truncation="longest_first", max_length=max_length, return_tensors="pt"
    )
    with torch.inference_mode():
        return float(model(**features).logits[0, 0])


TINY = pl.DataFrame(
    {
        "query_id": [1, 1, 1, 1, 1, 2, 2, 2],
        "product_id": ["a", "b", "c", "d", "e", "a", "f", "g"],
        "query": ["wireless mouse"] * 5 + ["gluten free bread"] * 3,
        "doc": [
            "Logitech Wireless Mouse. Brand: Logitech. Color: Black.",
            "Logitech Wireless Mouse. Brand: Logitech. Color: Black.",  # a duplicate listing
            "LOGITECH WIRELESS MOUSE. BRAND: LOGITECH. COLOR: BLACK.",  # the same uncased input
            "USB C Cable. Brand: Acme.",
            "Wireless Mouse, pack of two. Color: Grey.",
            "Logitech Wireless Mouse. Brand: Logitech. Color: Black.",
            "Gluten Free Sandwich Bread. Brand: Acme.",
            "Whole Wheat Bread. Color: White.",
        ],
    }
)


def tiny_scoring(max_length: int = 64, batch_size: int = 3):
    model, tokenizer = tiny_model()
    tokens = crossencoders.PairTokens(tokenizer, max_length)
    scorer = crossencoders.make_scorer(model, tokenizer, max_length, batch_size)
    return model, tokenizer, tokens, scorer


def test_tiny_model_scores_are_raw_logits_aligned_to_their_rows():
    model, tokenizer, tokens, scorer = tiny_scoring()
    shuffled = TINY.sample(fraction=1.0, shuffle=True, seed=1)
    out, stats = crossencoders.score_pairs(
        shuffled, scorer, input_key=tokens, length=tokens.kept_length
    )
    got = as_dict(out)
    for qid, pid, query, doc in TINY.iter_rows():
        # The raw logit of a single-pair forward pass, not a sigmoid of it.
        assert got[(qid, pid)] == pytest.approx(
            direct_logit(model, tokenizer, query, doc, 64), abs=1e-5
        )
    assert min(got.values()) < 0.0  # outside (0, 1): no sigmoid anywhere
    again, _ = crossencoders.score_pairs(TINY, scorer, input_key=tokens, length=tokens.kept_length)
    assert as_dict(again) == got  # bit-identical whatever the row order
    assert scorer.tally["pairs"] == 2 * stats["n_inputs"]
    assert scorer.tally["batches"] == 2 * -(-stats["n_inputs"] // 3)


def test_tiny_model_ties_exactly_the_token_identical_pairs():
    _, _, tokens, scorer = tiny_scoring()
    out, stats = crossencoders.score_pairs(
        TINY, scorer, input_key=tokens, length=tokens.kept_length
    )
    got = as_dict(out)
    # a, b (same string) and c (the same uncased tokens) are one input: one logit, an exact tie.
    assert got[(1, "a")] == got[(1, "b")] == got[(1, "c")]
    assert len({got[(1, p)] for p in "ade"}) == 3
    assert (stats["n_rows"], stats["n_pair_strings"], stats["n_inputs"]) == (8, 7, 6)
    assert (stats["tied_groups"], stats["tied_rows"]) == (1, 3)
    assert stats["tied_groups_with_different_docs"] == 1
    assert stats["tied_groups_with_different_inputs"] == 0


def test_pair_tokens_key_the_input_after_truncation_and_count_what_was_cut():
    _, tokenizer, _, _ = tiny_scoring()
    max_length = 12
    tokens = crossencoders.PairTokens(tokenizer, max_length)
    query = "mouse"  # [CLS] mouse [SEP] doc [SEP]: 3 special tokens, so 8 document tokens survive
    kept = ["alpha"] * 7
    pairs = {
        "short": query + SEP + "wireless mouse",
        "last kept a": query + SEP + " ".join([*kept, "beta", "gamma"]),
        "last kept b": query + SEP + " ".join([*kept, "delta", "gamma"]),  # differs at token 8
        "first cut": query + SEP + " ".join([*kept, "beta", "delta"]),  # differs at token 9 only
    }
    keys = dict(zip(pairs, tokens(list(pairs.values()))))
    assert keys["last kept a"] != keys["last kept b"]
    assert keys["last kept a"] == keys["first cut"]  # the difference was truncated away
    assert len(keys["last kept a"]) == max_length * 5  # 4 bytes per id, 1 per token type
    assert tokens.kept_length(pairs["short"]) == 6
    assert tokens.kept_length(pairs["first cut"]) == max_length
    cut = tokens.truncation(list(pairs.values()) + [pairs["first cut"]])
    assert (cut["pairs"], cut["pairs_truncated"]) == (5, 4)
    assert (cut["distinct_pair_strings"], cut["distinct_pair_strings_truncated"]) == (4, 3)
    assert cut["untruncated_tokens"]["max"] == 13


def test_the_l3_scorer_passes_the_perturbation_check():
    """plan 2.2: shuffled candidates and catalog, renamed and relabeled ids, and subsets of each
    list must leave the scores alone (neural tolerance) and the rankings identical."""
    model, tokenizer = tiny_model()
    candidates = TINY.select("query_id", "product_id", "query")
    titles = {p: d.split(".")[0] for p, d in zip(TINY["product_id"], TINY["doc"])}
    products = pl.DataFrame(
        {
            "product_id": list(titles),
            "title": list(titles.values()),
            "brand": ["Logitech", "", "", "Acme", "", "Acme", ""],
            "color": ["Black", "Black", "", "", "Grey", "", "White"],
        }
    )

    def make_score_fn():
        tokens = crossencoders.PairTokens(tokenizer, 64)
        scorer = crossencoders.make_scorer(model, tokenizer, 64, 2)

        def score_fn(cands, prods):
            frame = crossencoders.attach_documents(cands, prods)
            scores, _ = crossencoders.score_pairs(
                frame, scorer, input_key=tokens, length=tokens.kept_length
            )
            aligned = (
                cands.select("query_id", "product_id")
                .with_row_index("row")
                .join(scores, on=["query_id", "product_id"], how="left")
                .sort("row")
            )
            return aligned["score"].to_numpy()

        return score_fn

    report = leakage.perturbation_check(
        None, candidates, products, "neural", make_score_fn=make_score_fn
    )
    assert report.passed


# ------------------------------------------------------------ whole jobs on a tiny ESCI tree

PRODUCTS = {
    "A": ("Logitech Wireless Mouse", "Logitech", "Black"),
    "B": ("Logitech Wireless Mouse", "Logitech", "Black"),  # a duplicate listing of A
    "C": ("USB C Cable", "Acme", None),
    "D": ("USB C to USB C Cable, 6 ft", None, "White"),
    "E": ("Gluten Free Sandwich Bread", "Acme", None),
    "F": ("Whole Wheat Bread", None, None),
    "H": ("LOGITECH WIRELESS MOUSE", "LOGITECH", "BLACK"),  # one input with A, uncased
}
LISTS = {
    "train": [(1, "wireless mouse", "ABCH", "EESI"), (2, "usb c cable", "CDA", "EEI")],
    "dev": [(3, "gluten free bread", "EFA", "EII"), (4, "usb c cable", "CDH", "ESI")],
    "test": [(5, "Wireless Mouse", "AHBD", "EEEI"), (6, "bread", "EF", "EE")],
}


@pytest.fixture
def tiny_esci(tmp_path, monkeypatch):
    """A tiny prepared ESCI tree and cleaned catalog in a temporary ESCI_DATA, scored on the CPU
    by the tiny model through the real run_crossencoder path: candidate pairs from the cached
    catalog, the shard cache with 2-input shards, write_run's coverage checks, is_current.
    Returns the scorer's calls."""
    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    pl.DataFrame(
        {
            "product_id": list(PRODUCTS),
            "product_title": [t for t, _, _ in PRODUCTS.values()],
            "product_brand": [b for _, b, _ in PRODUCTS.values()],
            "product_color": [c for _, _, c in PRODUCTS.values()],
            "product_bullet_point": [None] * len(PRODUCTS),
            "product_description": [None] * len(PRODUCTS),
        },
        schema_overrides={"product_bullet_point": pl.String, "product_description": pl.String},
    ).write_parquet(prepared / "us_products.parquet")

    def rows(split: str) -> pl.DataFrame:
        return pl.DataFrame(
            [
                (q, query, query.lower(), p, "other", label, split)
                for q, query, ps, labels in LISTS[split]
                for p, label in zip(ps, labels)
            ],
            schema=[
                "query_id",
                "query",
                "query_norm",
                "product_id",
                "source",
                "esci_label",
                "role",
            ],
            orient="row",
        )

    pl.concat([rows("train"), rows("dev")]).write_parquet(prepared / "us_train_dev.parquet")
    rows("test").drop("esci_label", "role").write_parquet(prepared / "us_test_candidates.parquet")
    text.product_frame(build=True)

    model, tokenizer = tiny_model()
    calls: list[list[str]] = []
    real_make_scorer = crossencoders.make_scorer

    def make_scorer(m, t, max_length, batch_size):
        inner = real_make_scorer(m, t, max_length, batch_size)

        def score(strings):
            calls.append(list(strings))
            return inner(strings)

        score.tally = inner.tally
        return score

    monkeypatch.setattr(crossencoders, "SHARD_SIZE", 2)
    monkeypatch.setattr(crossencoders, "load_model", lambda spec, device: (model, tokenizer))
    monkeypatch.setattr(crossencoders, "describe_model", lambda m, t, spec: dict(FAKE_FACTS))
    monkeypatch.setattr(crossencoders, "device_facts", lambda d: {"kind": d, "name": "fake"})
    monkeypatch.setattr(crossencoders, "make_scorer", make_scorer)
    return calls


class Until:
    """A budget that runs out as soon as done() is true."""

    def __init__(self, done):
        self.done = done

    def expired(self) -> bool:
        return self.done()

    def remaining_s(self) -> float:
        return float("inf")


def sidecar(system: str, split: str) -> dict:
    path = runs.run_path("A", split, system).with_suffix(".json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_job_writes_run_files_and_resumes_from_cached_shards(tiny_esci):
    calls, spec = tiny_esci, crossencoders.CROSS_ENCODERS["minilm-l6"]
    run = functools.partial(crossencoders.run_crossencoder, spec, ["dev", "test"], device="cpu",
                            log=quiet)  # fmt: skip

    assert not run(budget=Until(lambda: len(calls) >= 1))  # PARTIAL after one shard
    assert not runs.run_exists("A", "dev", spec.system)
    assert run()  # DONE: resumes from the cached shard
    model, tokenizer = tiny_model()
    for split in ("dev", "test"):
        written = runs.read_run("A", split, spec.system)
        pairs = crossencoders.candidate_pairs(split)
        joined = written.join(pairs, on=["query_id", "product_id"])
        assert joined.height == written.height == pairs.height
        for score, query, doc in joined.select("score", "query", "doc").iter_rows():
            assert score == pytest.approx(direct_logit(model, tokenizer, query, doc, 128), abs=1e-5)
    dev = sidecar(spec.system, "dev")
    assert dev["rung"] == "L3" and dev["model_revisions"] == {spec.model_id: spec.revision}
    assert dev["config"]["recipe"]["max_length"] == 128
    assert dev["config"]["recipe"]["catalog"] == text.catalog_cache_status()["key"]
    stats = dev["config"]["stats"]
    assert (stats["n_rows"], stats["n_inputs"]) == (6, 6)
    assert (stats["n_shards"], stats["n_cached_shards"]) == (3, 1)  # 2 inputs a shard
    assert dev["config"]["truncation"]["pairs_truncated"] == 0
    assert dev["code_sha256"] == crossencoders.code_sha256()
    assert "possibly test-contaminated" not in dev["description"]
    test = sidecar(spec.system, "test")
    # Test product A, its duplicate B and the uncased H are one input: an exact tie of three.
    assert (test["config"]["stats"]["tied_groups"], test["config"]["stats"]["tied_rows"]) == (1, 3)
    assert test["config"]["stats"]["tied_groups_with_different_inputs"] == 0
    assert (test["config"]["stats"]["n_inputs"], test["config"]["stats"]["n_shards"]) == (4, 2)
    scored = sum(len(c) for c in calls)
    assert scored == stats["n_inputs"] + test["config"]["stats"]["n_inputs"]  # each input once
    assert not crossencoders._cache_dir(spec, "dev").exists()  # cleared at DONE

    calls.clear()
    assert run() and not calls  # both current: nothing rescored
    assert run(force=True) and len(calls) == 3 + 2  # forced: every shard of both splits again


def test_a_changed_catalog_makes_the_run_stale(tiny_esci, monkeypatch):
    spec = crossencoders.CROSS_ENCODERS["minilm-l6"]
    assert crossencoders.run_crossencoder(spec, ["dev"], device="cpu", log=quiet)
    key = text.catalog_cache_status()["key"]
    assert crossencoders.is_current(spec, "dev", key)
    assert not crossencoders.is_current(spec, "dev", {**key, "cleaning_sha256": "other"})
    assert not crossencoders.is_current(dataclasses.replace(spec, max_length=256), "dev", key)


def test_a_refused_gpu_lock_is_reported_not_partial(tiny_esci, monkeypatch, capsys):
    """Another session's hold must stop a repeat-until-DONE caller: exit 3, never PARTIAL."""
    from esci_search import cli, gpu

    def refuse(job, **kwargs):
        raise RuntimeError("GPU held by another session per GPU_LEDGER.md: 'grpo'")

    monkeypatch.setattr(gpu, "lock", refuse)
    with pytest.raises(crossencoders.GpuUnavailable, match="another session"):
        crossencoders.run_crossencoder(
            crossencoders.CROSS_ENCODERS["bge-m3"], ["dev"], device="cuda"
        )
    argv = ["crossencoders", "score", "--model", "minilm-l6", "--splits", "dev"]
    assert cli.main([*argv, "--device", "cuda"]) == 3
    out = capsys.readouterr().out
    assert "GPU UNAVAILABLE L3-msmarco-minilm-l6" in out
    assert "PARTIAL" not in out and "DONE" not in out
    assert not tiny_esci  # nothing was scored


def test_the_cli_prints_done_and_the_dev_sanity_check(tiny_esci, capsys):
    from esci_search import cli

    argv = ["crossencoders", "score", "--model", "minilm-l12", "--splits", "dev,test"]
    assert cli.main([*argv, "--device", "cpu", "--max-minutes", "5"]) == 0
    out = capsys.readouterr().out
    assert "DONE L3-msmarco-minilm-l12 [dev,test]" in out
    assert "dev: within-query Spearman(score, gain)" in out


def test_report_reads_dev_and_refuses_test(tiny_esci):
    spec = crossencoders.CROSS_ENCODERS["minilm-l6"]
    assert crossencoders.run_crossencoder(spec, ["dev"], device="cpu", log=quiet)
    rep = crossencoders.report("dev", [spec.system, "L2-minilm-l12-zs"], bootstrap=True)
    assert rep["missing"] == ["L2-minilm-l12-zs"] and rep["best_l3"] == spec.system
    row = rep["systems"][spec.system]
    assert row["n"] == 2 and 0.0 <= row["ndcg"] <= 1.0
    assert set(crossencoders.REPORT_METRICS) <= set(row)
    assert "| L3-msmarco-minilm-l6 | 2 |" in crossencoders.format_report(rep)
    with pytest.raises(PermissionError):
        crossencoders.report("test")


# ---------------------------------------------------- the real data and models, -m data


@pytest.mark.data
def test_candidate_pairs_cover_the_dev_candidates_exactly():
    pairs = crossencoders.candidate_pairs("dev")
    cands = runs.candidates("dev")
    assert pairs.height == cands.height == 82_360
    assert pairs.join(cands, on=["query_id", "product_id"], how="anti").height == 0
    assert pairs.null_count().sum_horizontal().item() == 0
    sample = pairs.sample(50, seed=0)
    products = text.product_frame(columns=["title", "brand", "color"])
    by_id = {r["product_id"]: r for r in products.filter(
        pl.col("product_id").is_in(sample["product_id"].implode())).iter_rows(named=True)}  # fmt: skip
    for pid, doc in sample.select("product_id", "doc").iter_rows():
        assert doc == text.doc_text(by_id[pid], "tbc")
    raw = dict(cands.select("query_id", "query").unique().iter_rows())
    assert all(raw[q] == query for q, query in sample.select("query_id", "query").iter_rows())


def _cached_or_skip(spec):
    pytest.importorskip("transformers")
    if crossencoders._cached_file(spec, "config.json") is None:
        pytest.skip(f"{spec.model_id} at the pinned revision is not in the local HF cache")


@pytest.mark.data
@pytest.mark.parametrize("key", sorted(crossencoders.CROSS_ENCODERS))
def test_real_tokenizer_keys_and_truncation_boundary(key):
    """The key is what the pinned model sees: the MiniLMs are uncased, bge is cased, and the
    truncation boundary sits exactly at the spec's max_length."""
    spec = crossencoders.CROSS_ENCODERS[key]
    _cached_or_skip(spec)
    tokenizer = crossencoders.load_tokenizer(spec)
    tokens = crossencoders.PairTokens(tokenizer, spec.max_length)
    a, b = tokens(
        ["wireless mouse" + SEP + "Logitech Mouse.", "WIRELESS MOUSE" + SEP + "logitech mouse."]
    )
    assert (a == b) == key.startswith("minilm")

    word = next(
        w for w in (" alpha", " x", " beta", " delta")
        if len(tokenizer(w.strip(), add_special_tokens=False)["input_ids"]) == 1
    )  # fmt: skip
    other = next(
        w for w in (" gamma", " y", " omega", " zeta")
        if len(tokenizer(w.strip(), add_special_tokens=False)["input_ids"]) == 1
    )  # fmt: skip
    specials = len(tokenizer("mouse", word.strip())["input_ids"]) - 2  # the pair template's
    n_kept = spec.max_length - specials - 1  # document tokens after a one-token query
    stem = word.strip() + word * (n_kept - 2)
    last_kept_a = "mouse" + SEP + stem + word + other + other
    last_kept_b = "mouse" + SEP + stem + other + other + other
    first_cut = "mouse" + SEP + stem + word + other + word
    ka, kb, kc = tokens([last_kept_a, last_kept_b, first_cut])
    assert len(ka) == spec.max_length * 5
    assert ka != kb and ka == kc


@pytest.mark.data
@pytest.mark.parametrize("key", sorted(crossencoders.CROSS_ENCODERS))
def test_written_dev_run_matches_an_independent_cpu_recompute(key):
    """sentence-transformers' CrossEncoder (identity activation) on the CPU, on 24 sampled dev
    rows, against the written dev run file: same raw logits within fp32 noise."""
    spec = crossencoders.CROSS_ENCODERS[key]
    if not runs.run_exists("A", "dev", spec.system):
        pytest.skip(f"no dev run file for {spec.system}")
    _cached_or_skip(spec)
    import torch
    from sentence_transformers import CrossEncoder

    torch.set_float32_matmul_precision("highest")
    model = CrossEncoder(
        spec.model_id,
        revision=spec.revision,
        max_length=spec.max_length,
        activation_fn=torch.nn.Identity(),
        device="cpu",
        local_files_only=True,
    )
    written = runs.read_run("A", "dev", spec.system)
    sample = crossencoders.candidate_pairs("dev").sample(24, seed=0)
    joined = sample.join(written, on=["query_id", "product_id"])
    predicted = model.predict(
        list(zip(joined["query"].to_list(), joined["doc"].to_list())), batch_size=8
    )
    np.testing.assert_allclose(joined["score"].to_numpy(), predicted, rtol=0, atol=2e-4)
    side = sidecar(spec.system, "dev")
    assert side["config"]["recipe"] == crossencoders.run_recipe(
        spec, text.catalog_cache_status()["key"]
    )
    assert side["config"]["stats"]["n_rows"] == 82_360
