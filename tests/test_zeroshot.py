"""Tests for the L2 zero-shot bi-encoder scoring path. CPU only.

The default tests are synthetic: a fake encoder, and for the job-level tests a tiny prepared ESCI
tree in a temporary ESCI_DATA. `-m data` adds the prepared-table check and the real-model checks,
which load the pinned models from the local Hugging Face cache (skipped when they're not cached).
"""

import dataclasses
import functools
import hashlib
import json

import numpy as np
import polars as pl
import pytest

from esci_search import config, runs, zeroshot

MOUSE = "Logitech M185 Wireless Mouse"
CABLE = "USB-C Charging Cable, 6 ft"

# Query 10 has two products with the same title (A, B); product A also appears under query 20;
# product G has a null title.
FRAME = pl.DataFrame(
    {
        "query_id": [10, 10, 10, 20, 20, 30, 30, 30],
        "product_id": ["A", "B", "C", "A", "D", "E", "F", "G"],
        "query": ["wireless mouse"] * 3 + ["usb c cable"] * 2 + ["gluten free bread"] * 3,
        "title": [
            MOUSE,
            MOUSE,
            CABLE,
            MOUSE,
            CABLE,
            "Gluten-Free Sandwich Bread",
            "Whole Wheat Bread",
            None,
        ],
    }
)


def fake_vector(text: str, dim: int = 8) -> np.ndarray:
    """A fixed pseudo-embedding per string. Not unit length, so the cosine has work to do."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    return np.random.default_rng(seed).standard_normal(dim).astype(np.float32) * (1 + len(text) % 3)


class FakeEncoder:
    """Records each call. jitter > 0 nudges every vector by its position in the batch, the way
    padding and kernel choice on a GPU can nudge a string's embedding with its batch neighbours."""

    def __init__(self, jitter: float = 0.0):
        self.calls: list[list[str]] = []
        self.jitter = jitter

    def __call__(self, texts):
        self.calls.append(list(texts))
        vectors = np.stack([fake_vector(t) for t in texts])
        return vectors + self.jitter * np.arange(len(texts), dtype=np.float32)[:, None]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def as_dict(scores: pl.DataFrame) -> dict:
    return {(q, p): s for q, p, s in scores.select("query_id", "product_id", "score").iter_rows()}


def lowercase(texts: list[str]) -> list[str]:
    """A stand-in input key: an uncased model cannot tell "Mouse" from "mouse"."""
    return [t.lower() for t in texts]


def quiet(line: str) -> None:
    pass


def test_scores_align_with_query_and_product_ids():
    shuffled = FRAME.sample(fraction=1.0, shuffle=True, seed=0)
    out, _ = zeroshot.score_candidates(shuffled, FakeEncoder(), FakeEncoder())
    got = as_dict(out)
    assert out.height == len(got) == FRAME.height
    for qid, pid, query, title in FRAME.iter_rows():
        assert got[(qid, pid)] == pytest.approx(
            cosine(fake_vector(query), fake_vector(title or "")), abs=1e-12
        )
    # Row order is irrelevant: the original order gives bit-identical scores per (query, product).
    original, _ = zeroshot.score_candidates(FRAME, FakeEncoder(), FakeEncoder())
    assert as_dict(original) == got


def test_identical_titles_get_identical_scores_even_with_a_batch_sensitive_encoder():
    jittery = FakeEncoder(jitter=1e-3)
    same = jittery([MOUSE, MOUSE])
    assert not np.array_equal(same[0], same[1])  # the encoder really is batch-sensitive

    out, stats = zeroshot.score_candidates(
        FRAME, FakeEncoder(jitter=1e-3), FakeEncoder(jitter=1e-3)
    )
    got = as_dict(out)
    assert got[(10, "A")] == got[(10, "B")]  # exact tie, not approximately equal
    assert got[(10, "A")] != got[(10, "C")]
    assert stats["tied_groups"] == 1 and stats["tied_rows"] == 2
    assert stats["tied_groups_with_different_strings"] == 0
    assert stats["tied_groups_with_different_inputs"] == 0


def test_strings_that_are_one_model_input_share_one_embedding():
    """Titles differing only in case are one input to an uncased model: encoded once, tied exactly."""
    frame = pl.DataFrame(
        {
            "query_id": [1, 1, 1, 2],
            "product_id": ["a", "b", "c", "a"],
            "query": ["mouse", "mouse", "mouse", "Mouse"],
            "title": ["Wireless Mouse", "WIRELESS MOUSE", "Cable", "Wireless Mouse"],
        }
    )
    queries, docs = FakeEncoder(jitter=1e-3), FakeEncoder(jitter=1e-3)
    out, stats = zeroshot.score_candidates(frame, queries, docs, input_key=lowercase)
    got = as_dict(out)
    assert got[(1, "a")] == got[(1, "b")] != got[(1, "c")]
    assert got[(2, "a")] == got[(1, "a")]  # "Mouse" and "mouse" are one query input too
    # Each group is encoded once, through its smallest string ("WIRELESS MOUSE" < "Wireless Mouse").
    assert docs.calls == [["Cable", "WIRELESS MOUSE"]] and queries.calls == [["Mouse"]]
    assert (stats["n_doc_strings"], stats["n_doc_inputs"]) == (3, 2)
    assert stats["tied_groups_with_different_strings"] == 1
    assert stats["tied_groups_with_different_inputs"] == 0

    # Without the key, the batch-sensitive encoder breaks the tie by a hair: the bug it prevents.
    plain, _ = zeroshot.score_candidates(frame, FakeEncoder(1e-3), FakeEncoder(1e-3))
    assert as_dict(plain)[(1, "a")] != as_dict(plain)[(1, "b")]


def test_model_inputs_depend_only_on_the_set_of_texts():
    texts = ["b", "B", "a", "b", "A"]
    reps, codes, n_strings = zeroshot.model_inputs(texts, lowercase)
    assert (reps, n_strings) == (["A", "B"], 4)
    assert [reps[c] for c in codes] == ["B", "B", "A", "B", "A"]
    assert zeroshot.model_inputs(list(reversed(texts)), lowercase)[0] == reps


def test_each_distinct_string_is_encoded_once_and_only_queries_get_the_prefix():
    queries, docs = FakeEncoder(), FakeEncoder()
    zeroshot.score_candidates(FRAME, queries, docs, query_prefix="Q: ")
    assert len(queries.calls) == len(docs.calls) == 1
    assert queries.calls[0] == ["Q: gluten free bread", "Q: usb c cable", "Q: wireless mouse"]
    assert sorted(docs.calls[0]) == docs.calls[0]
    assert set(docs.calls[0]) == {
        MOUSE,
        CABLE,
        "Gluten-Free Sandwich Bread",
        "Whole Wheat Bread",
        "",
    }


def test_model_specs_match_the_rung_definition():
    minilm, bge = zeroshot.BIENCODERS["minilm-l12"], zeroshot.BIENCODERS["bge-small"]
    assert (minilm.model_id, minilm.system) == (
        "sentence-transformers/all-MiniLM-L12-v2",
        "L2-minilm-l12-zs",
    )
    assert (bge.model_id, bge.system) == ("BAAI/bge-small-en-v1.5", "L2-bge-small-zs")
    assert minilm.query_prefix == minilm.doc_prefix == bge.doc_prefix == ""
    assert bge.query_prefix == "Represent this sentence for searching relevant passages: "
    for spec in (minilm, bge):
        assert len(spec.revision) == 40 and int(spec.revision, 16) >= 0  # a full commit sha
        assert spec.recipe()["text_field"] == "product_title"


def test_the_sidecar_description_names_the_inputs_and_the_test_exposure():
    """Built from the spec: bge's says its queries carry the instruction and that its training
    data hasn't been checked against the ESCI test (plan 2.3: "possibly test-contaminated")."""
    minilm, bge = zeroshot.BIENCODERS["minilm-l12"], zeroshot.BIENCODERS["bge-small"]
    instruction = '"Represent this sentence for searching relevant passages: " + raw query'
    assert f"Query input: {instruction}." in bge.description()
    assert "Query input: raw query." in minilm.description()
    for spec in (minilm, bge):
        assert "Title input: raw product_title." in spec.description()
        assert spec.revision[:12] in spec.description()
    assert "possibly test-contaminated" in bge.description()
    assert "possibly test-contaminated" not in minilm.description()
    assert "0.8292" in minilm.description() and "0.8292" not in bge.description()


class StopAfter:
    """A budget that allows n more shards, then reports itself expired."""

    def __init__(self, n: int):
        self.n = n

    def expired(self) -> bool:
        self.n -= 1
        return self.n < 0


def test_encode_sharded_stops_on_budget_and_resumes_from_cached_shards(tmp_path):
    texts = [f"title {i}" for i in range(10)]
    quiet_4 = {"shard_size": 4, "log": quiet}
    encoder, tally = FakeEncoder(), {}
    assert (
        zeroshot.encode_sharded(
            texts, encoder, tmp_path, "doc", "model-a", budget=StopAfter(1), tally=tally, **quiet_4
        )
        is None
    )
    assert encoder.calls == [texts[:4]]
    assert tally == {"shards": 1, "cached": 0}

    resumed = zeroshot.encode_sharded(
        texts, encoder, tmp_path, "doc", "model-a", tally=tally, **quiet_4
    )
    assert encoder.calls[1:] == [texts[4:8], texts[8:]]  # shard 0 came from disk
    assert tally == {"shards": 3, "cached": 1}
    np.testing.assert_array_equal(resumed, FakeEncoder()(texts))

    other = FakeEncoder()  # another salt (model or encoder settings) must not reuse the shards
    zeroshot.encode_sharded(texts, other, tmp_path, "doc", "model-b", tally=tally, **quiet_4)
    assert len(other.calls) == 3 and tally == {"shards": 3, "cached": 0}


FAKE_FACTS = {
    "modules": ["Transformer", "Pooling", "Normalize"],
    "pooling": "mean",
    "max_seq_length": 128,
    "embedding_dim": 8,
    "attention": "sdpa",
    "float32_matmul_precision": "highest",
    "versions": {
        "torch": "2.14.1+cu130",
        "transformers": "5.21.0",
        "sentence_transformers": "6.2.0",
    },
}
GPU = {"kind": "cuda", "name": "NVIDIA GeForce RTX 5070 Ti"}


def test_cache_salt_covers_every_setting_that_can_move_embedding_bits():
    minilm, bge = zeroshot.BIENCODERS["minilm-l12"], zeroshot.BIENCODERS["bge-small"]
    base = zeroshot.cache_salt(minilm, FAKE_FACTS, GPU, 256)
    newer_torch = {**FAKE_FACTS["versions"], "torch": "2.15.0+cu130"}
    variants = {
        "model": zeroshot.cache_salt(bge, FAKE_FACTS, GPU, 256),
        "recipe": zeroshot.cache_salt(
            dataclasses.replace(minilm, query_prefix="query: "), FAKE_FACTS, GPU, 256
        ),
        "batch size": zeroshot.cache_salt(minilm, FAKE_FACTS, GPU, 128),
        "TF32": zeroshot.cache_salt(
            minilm, {**FAKE_FACTS, "float32_matmul_precision": "high"}, GPU, 256
        ),
        "attention": zeroshot.cache_salt(minilm, {**FAKE_FACTS, "attention": "eager"}, GPU, 256),
        "library": zeroshot.cache_salt(minilm, {**FAKE_FACTS, "versions": newer_torch}, GPU, 256),
        "truncation": zeroshot.cache_salt(minilm, {**FAKE_FACTS, "max_seq_length": 256}, GPU, 256),
        "device": zeroshot.cache_salt(
            minilm, FAKE_FACTS, {"kind": "cpu", "name": "x86", "torch_threads": 8}, 256
        ),
    }
    assert base not in variants.values() and len(set(variants.values())) == len(variants)
    # The content decides, not the order of the facts.
    assert zeroshot.cache_salt(minilm, dict(reversed(FAKE_FACTS.items())), GPU, 256) == base


# ------------------------------------------------------------- whole jobs on a tiny ESCI tree

TITLES = {
    "A": MOUSE,
    "B": MOUSE,  # a duplicate listing of A
    "C": CABLE,
    "D": "USB-C to USB-C Cable",
    "E": "Gluten-Free Sandwich Bread",
    "F": "Whole Wheat Bread",
    "G": None,
    "H": MOUSE.upper(),  # one model input with A under an uncased model
}
LISTS = {
    "train": [(1, "wireless mouse", "ABCH"), (2, "usb c cable", "CDA")],
    "dev": [(3, "gluten free bread", "EFG"), (4, "usb c cable", "CD")],
    "test": [(5, "Wireless Mouse", "AHD"), (6, "bread", "EFG")],
}
SPLITS = ["train", "dev", "test"]


@pytest.fixture
def tiny_esci(tmp_path, monkeypatch):
    """A tiny prepared ESCI tree in a temporary ESCI_DATA, scored by a fake model on CPU.

    run_biencoder runs for real (candidate texts, the shard cache with 2-string shards,
    write_run's coverage checks, is_current) but without torch. Returns the encoder's calls as
    (batch_size, texts).
    """
    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    products = {"product_id": list(TITLES), "product_title": list(TITLES.values())}
    pl.DataFrame(products).write_parquet(prepared / "us_products.parquet")

    def rows(split: str) -> pl.DataFrame:
        return pl.DataFrame(
            [
                (q, text, text.lower(), p, "other", "E", split)
                for q, text, ps in LISTS[split]
                for p in ps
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

    calls: list[tuple[int, list[str]]] = []

    def make_encoder(model, batch_size=zeroshot.DEFAULT_BATCH_SIZE):
        fake = FakeEncoder()

        def encode(texts):
            calls.append((batch_size, list(texts)))
            return fake(texts)

        return encode

    monkeypatch.setattr(zeroshot, "SHARD_SIZE", 2)
    monkeypatch.setattr(zeroshot, "load_biencoder", lambda spec, device: object())
    monkeypatch.setattr(zeroshot, "describe_model", lambda model: dict(FAKE_FACTS))
    monkeypatch.setattr(zeroshot, "device_facts", lambda device: {"kind": device, "name": "fake"})
    monkeypatch.setattr(zeroshot, "make_encoder", make_encoder)
    monkeypatch.setattr(zeroshot, "make_input_key", lambda model: lowercase)
    return calls


@pytest.fixture
def writes(monkeypatch) -> list[str]:
    """The split of every run file written through runs.write_run, in order."""
    written: list[str] = []
    real = runs.write_run

    def write_run(frame, **kwargs):
        written.append(kwargs["split"])
        return real(frame, **kwargs)

    monkeypatch.setattr(runs, "write_run", write_run)
    return written


class Until:
    """A budget that runs out as soon as done() is true."""

    def __init__(self, done):
        self.done = done

    def expired(self) -> bool:
        return self.done()

    def remaining_s(self) -> float:
        return float("inf")


def sidecar(spec: zeroshot.BiEncoder, split: str) -> dict:
    path = runs.run_path("A", split, spec.system).with_suffix(".json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_resumed_job_reuses_cached_shards_only_under_the_same_encoder_settings(tiny_esci):
    calls, spec = tiny_esci, zeroshot.BIENCODERS["minilm-l12"]
    run = functools.partial(zeroshot.run_biencoder, spec, ["dev"], device="cpu", log=quiet)

    assert not run(batch_size=256, budget=Until(lambda: len(calls) >= 2))  # PARTIAL, 2 shards
    # Resumed under another batch size: the batch-256 shards are not reused. Batch composition
    # alone moves fp32 embeddings in the last bits, and the sidecar would say 128.
    assert run(batch_size=128)
    side = sidecar(spec, "dev")
    stats = side["config"]["stats"]
    n_shards = stats["n_query_shards"] + stats["n_doc_shards"]
    assert (stats["n_query_shards"], stats["n_doc_shards"]) == (1, 3)  # 5 title inputs in 2s
    assert stats["n_cached_query_shards"] == stats["n_cached_doc_shards"] == 0
    assert [batch for batch, _ in calls[2:]] == [128] * n_shards
    assert side["config"]["batch_size"] == 128
    assert side["config"]["cache_salt"] == zeroshot.cache_salt(
        spec, FAKE_FACTS, {"kind": "cpu", "name": "fake"}, 128
    )

    # Resumed under the same settings, they are reused, and the sidecar counts them.
    calls.clear()
    assert not run(force=True, budget=Until(lambda: len(calls) >= 2))
    assert run(force=True)
    stats = sidecar(spec, "dev")["config"]["stats"]
    assert stats["n_cached_query_shards"] + stats["n_cached_doc_shards"] == 2
    assert len(calls) == n_shards  # every shard encoded exactly once across the two calls


def test_a_repeated_forced_job_continues_instead_of_starting_over(tiny_esci, writes):
    spec = zeroshot.BIENCODERS["minilm-l12"]
    run = functools.partial(zeroshot.run_biencoder, spec, SPLITS, device="cpu", log=quiet)
    marker = zeroshot._force_marker(spec)

    assert run() and writes == SPLITS
    assert run() and writes == SPLITS  # everything current: nothing rewritten

    writes.clear()
    assert not run(force=True, budget=Until(lambda: len(writes) >= 1))  # PARTIAL after train
    assert writes == ["train"] and marker.exists()
    # A forced call that rewrites nothing (here: out of time at once) leaves the job intact.
    assert not run(force=True, batch_size=128, budget=Until(lambda: True))
    assert run(force=True)  # the same forced command again: dev and test only
    assert writes == SPLITS
    assert not marker.exists()  # DONE ends the forced job...

    writes.clear()
    assert run(force=True) and writes == SPLITS  # ...so the next --force starts a new one

    writes.clear()
    assert not run(force=True, budget=Until(lambda: len(writes) >= 1))
    assert run(force=True, batch_size=128)  # other settings: a new forced job, everything
    assert writes == ["train", *SPLITS] and not marker.exists()


def test_a_refused_gpu_lock_is_reported_not_partial(tmp_path, monkeypatch, capsys):
    """Another session's hold must stop a repeat-until-DONE caller: exit 3, never PARTIAL."""
    from esci_search import cli, gpu

    monkeypatch.setenv("ESCI_DATA", str(tmp_path))  # nothing here touches the real data

    def refuse(job, **kwargs):
        raise RuntimeError("GPU held by another session per GPU_LEDGER.md: 'grpo'")

    monkeypatch.setattr(gpu, "lock", refuse)
    with pytest.raises(zeroshot.GpuUnavailable, match="another session"):
        zeroshot.run_biencoder(zeroshot.BIENCODERS["bge-small"], ["dev"], device="cuda", force=True)

    argv = ["zeroshot", "biencoders", "--model", "minilm-l12", "--splits", "dev"]
    assert cli.main([*argv, "--device", "cuda", "--force"]) == 3
    out = capsys.readouterr().out
    assert "GPU UNAVAILABLE L2-minilm-l12-zs" in out and "PARTIAL" not in out and "DONE" not in out
    assert not list(tmp_path.rglob("force.json"))  # nothing was rewritten, so no forced job


def test_within_query_spearman():
    labels = pl.DataFrame(
        {
            "query_id": [1, 1, 1, 1, 2, 2, 2, 3, 3],
            "product_id": ["a", "b", "c", "d", "a", "b", "c", "a", "b"],
            "esci_label": ["E", "S", "C", "I", "E", "E", "I", "E", "E"],
        }
    )
    # Query 1 follows the gains (rho 1). Query 2 reverses them: score ranks (1, 2, 3) against
    # gain ranks (2.5, 2.5, 1) give rho -sqrt(3)/2. Query 3 has one distinct gain: undefined.
    run = labels.select("query_id", "product_id").with_columns(
        score=pl.Series([4.0, 3.0, 2.0, 1.0, 0.1, 0.2, 0.9, 0.5, 0.4])
    )
    out = zeroshot.within_query_spearman(run, labels)
    assert (out["n_queries"], out["n_undefined"]) == (2, 1)
    assert out["mean_rho"] == pytest.approx((1 - 3**0.5 / 2) / 2, abs=1e-12)
    with pytest.raises(ValueError):
        zeroshot.within_query_spearman(run.head(8), labels)


# ------------------------------------------------------------------ real models, -m data

MAX_SEQ_LENGTH = {"minilm-l12": 128, "bge-small": 512}


@functools.cache
def _cpu_model(key: str):
    pytest.importorskip("sentence_transformers")
    from huggingface_hub import try_to_load_from_cache

    spec = zeroshot.BIENCODERS[key]
    if not isinstance(
        try_to_load_from_cache(spec.model_id, "config.json", revision=spec.revision), str
    ):
        pytest.skip(f"{spec.model_id} at the pinned revision is not in the local HF cache")
    return zeroshot.load_biencoder(spec, "cpu")


@pytest.mark.data  # like the ESCI files, the HF cache is a local resource outside the repo
@pytest.mark.parametrize("key", sorted(zeroshot.BIENCODERS))
def test_real_model_input_key_and_ties_on_cpu(key):
    """The input key is exactly what the pinned model sees, prefix and truncation included.

    The tie guarantee rests on it: equal keys share one embedding, so they tie exactly. It is
    checked against the real tokenizer: case, spacing and accent variants merge; the query
    instruction is part of the input; and the truncation boundary sits exactly at the model's
    max_seq_length (128 for MiniLM, 512 for bge, the bge one after its 8-token instruction).
    """
    spec = zeroshot.BIENCODERS[key]
    model = _cpu_model(key)
    assert model.max_seq_length == MAX_SEQ_LENGTH[key]
    assert not getattr(model, "default_prompt_name", None)  # no prompt beyond our own prefix
    encode, input_key = zeroshot.make_encoder(model, batch_size=2), zeroshot.make_input_key(model)
    emb = encode(["wireless mouse"])
    assert emb.dtype == np.float32 and emb.shape == (1, 384)

    p = spec.query_prefix
    keys = input_key(
        [p + "Wireless Mouse", p + "  WIRELESS   mouse ", p + "wireless mousé", p + "wireless mice"]
    )
    assert keys[0] == keys[1] == keys[2] != keys[3]
    if p:
        assert input_key(["Wireless Mouse"])[0] != keys[0]  # the instruction is in the input

    # Exactly at the boundary: after [CLS] and the prefix, max_seq_length - 2 - len(prefix)
    # tokens survive. A difference in the last of them is a different input; one token later,
    # in the first dropped token, it is the same input. "x", "alpha", "beta" are single tokens.
    tokenizer = model.tokenizer
    for word in ("x", "alpha", "beta"):
        assert len(tokenizer(word, add_special_tokens=False)["input_ids"]) == 1
    n_prefix = len(tokenizer(p, add_special_tokens=False)["input_ids"]) if p else 0
    assert n_prefix == (8 if p else 0)
    kept = model.max_seq_length - 2 - n_prefix
    last_kept = input_key([p + "x " * (kept - 1) + w for w in ("alpha", "beta")])
    first_dropped = input_key([p + "x " * kept + w for w in ("alpha", "beta")])
    assert last_kept[0] != last_kept[1] and first_dropped[0] == first_dropped[1]

    frame = FRAME.filter(pl.col("query_id") == 10)
    for key_fn in (None, input_key):
        out, _ = zeroshot.score_candidates(
            frame, encode, encode, query_prefix=p, doc_prefix=spec.doc_prefix, input_key=key_fn
        )
        got = as_dict(out)
        assert got[(10, "A")] == got[(10, "B")] > got[(10, "C")]


have_prepared = (config.prepared_dir() / "us_products.parquet").exists()


@pytest.mark.data
@pytest.mark.skipif(
    not have_prepared, reason="prepared ESCI tables missing (uv run esci data prepare)"
)
def test_candidate_texts_cover_the_dev_candidates_exactly():
    frame = zeroshot.candidate_texts("dev")
    judged = runs.candidates("dev").select("query_id", "product_id")
    assert frame.height == judged.height
    assert frame.join(judged, on=["query_id", "product_id"], how="anti").height == 0
    assert frame.select(pl.col("query", "title").null_count().sum()).sum_horizontal().item() == 0
