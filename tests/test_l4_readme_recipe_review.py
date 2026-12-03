"""Review tests for rung L4 (the ESCI README recipe re-run): resume, holdout, leakage and run files.

Agent-written (2026-10-28), by the adversarial fidelity review of l4-readme-recipe. The fix
after that review removed the strict xfail on the finished-run reuse finding and added the
precision, same-config and code-hash tests next to it.

The fast tests run the real `finetune_l4.train()` loop on CPU. A tiny BERT and a tiny WordPiece
tokenizer stand in for the cross-encoder, CUDA calls inside finetune_l4 are mapped to CPU, and
gpu.lock is bypassed because no CUDA is touched. With those stand-ins, an uninterrupted run and a
run cut at an arbitrary step and resumed must feed the same batches in the same order (none
repeated, none skipped, drop_last honoured) and end with identical losses and weights. A
finished run is reused only for the same fingerprint.

The data tests check the trained artifacts on disk:
- the README holdout, re-derived from the raw examples file's row order (non-label columns only);
- no carve training query shares a normalized query string with dev, with or without the holdout;
- the train_summary fingerprints still match the current data assembly and recipe, at the
  holdout size each summary records (400, or 0 for a no-holdout carve retrain);
- complete per-step trajectories;
- the run files: coverage, sidecars, fp32 values, ties only between token-identical inputs, and
  an fp32 CPU recompute that tokenizes like inference.py.

Nothing here opens sealed/ or reads a test label.
"""

from __future__ import annotations

import builtins
import contextlib
import functools
import hashlib
import itertools
import json
import pathlib
import sys
import types

import numpy as np
import polars as pl
import pytest

from esci_search import config, runs
from esci_search import finetune_l4 as l4

# ------------------------------------------------------------------ CPU harness for train()

WORDS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
    "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
    "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu",
]  # fmt: skip
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
N_STEPS = 12
N_PAIRS = 32 * N_STEPS + 5  # drop_last must drop exactly 5 pairs
SEED = 7


def _synthetic_pairs(seed: int = 0, flip_gain_row: int | None = None):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(N_PAIRS):
        rows.append(
            {
                "query_id": i // 8 + 1,
                "product_id": f"P{i:04d}",
                "query": " ".join(rng.choice(WORDS, size=3)),
                "title": " ".join(rng.choice(WORDS, size=int(rng.integers(2, 9)))),
                "gain": float(rng.choice([1.0, 0.1, 0.01, 0.0])),
            }
        )
    if flip_gain_row is not None:
        rows[flip_gain_row]["gain"] = 1.0 - rows[flip_gain_row]["gain"]
    pairs = pl.DataFrame(rows).sort("query_id", "product_id")
    info = {
        "variant": "carve",
        "synthetic": True,
        "holdout_by_role": {},
        "train_pairs": pairs.height,
        "train_queries": int(pairs["query_id"].n_unique()),
    }
    return pairs, info


class _CutBudget:
    """expired() turns True on its (cut + 1)-th call; the loop asks once per finished step."""

    def __init__(self, cut: int):
        self.cut, self.calls = cut, 0

    def expired(self) -> bool:
        self.calls += 1
        return self.calls > self.cut

    def remaining_s(self) -> float:
        return 3600.0


@pytest.fixture
def harness(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from esci_search import gpu, jobs

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(SPECIAL + WORDS) + "\n", encoding="utf-8", newline="\n")
    base_tok = transformers.BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    batches: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    class RecordingTokenizer:
        def __init__(self, tok):
            self._tok = tok

        def __call__(self, *args, **kwargs):
            if len(args) == 2:
                batches.append((tuple(args[0]), tuple(args[1])))
            return self._tok(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._tok, name)

    bert_config = transformers.BertConfig(
        vocab_size=len(SPECIAL) + len(WORDS),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=1,
    )

    class FakeCrossEncoder:
        def __init__(self, *args, **kwargs):
            self.model = transformers.BertForSequenceClassification(bert_config)
            self.tokenizer = RecordingTokenizer(base_tok)

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.CrossEncoder = FakeCrossEncoder
    fake_st.__version__ = "stand-in"
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    # finetune_l4's own `import torch` gets a proxy whose cuda device is the CPU.
    real_device = torch.device

    class _DeviceMeta(type):
        def __instancecheck__(cls, obj):
            return isinstance(obj, real_device)

    class CpuForCuda(metaclass=_DeviceMeta):
        def __new__(cls, *args, **kwargs):
            if args and isinstance(args[0], str) and args[0].startswith("cuda"):
                return real_device("cpu")
            return real_device(*args, **kwargs)

    proxy = types.ModuleType("torch")
    proxy.__getattr__ = lambda name: getattr(torch, name)
    proxy.device = CpuForCuda
    proxy.cuda = types.SimpleNamespace(
        get_rng_state=lambda: torch.zeros(1, dtype=torch.uint8),
        set_rng_state=lambda state: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
        is_available=lambda: False,
    )
    real_import = builtins.__import__

    def import_hook(name, globals=None, locals=None, fromlist=(), level=0):
        if (
            name == "torch"
            and level == 0
            and not fromlist
            and (globals or {}).get("__name__") == l4.__name__
        ):
            return proxy
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_hook)

    @contextlib.contextmanager
    def no_lock(job, **kwargs):  # nothing here touches CUDA
        yield

    monkeypatch.setattr(gpu, "lock", no_lock)
    monkeypatch.setattr(l4, "model_dir", lambda variant, seed, smoke=False, tag="": tmp_path / tag)
    # A real learning rate and a short warmup, so optimizer and scheduler state visibly matter.
    monkeypatch.setitem(l4.RECIPE, "lr", 1e-3)
    monkeypatch.setitem(l4.RECIPE, "warmup_steps", 3)

    state = {"pairs": _synthetic_pairs()}
    monkeypatch.setattr(
        l4, "training_pairs", lambda variant, n_holdout=400, subset_queries=None: state["pairs"]
    )

    def run(tag: str, cut: int | None = None, **kwargs) -> bool:
        if cut is None:
            return l4.train("carve", SEED, tag=tag, save_every=0, log_every=1000, **kwargs)
        real_budget = jobs.Budget
        monkeypatch.setattr(jobs, "Budget", lambda max_minutes: _CutBudget(cut))
        try:
            return l4.train("carve", SEED, tag=tag, save_every=0, log_every=1000, **kwargs)
        finally:
            monkeypatch.setattr(jobs, "Budget", real_budget)

    return types.SimpleNamespace(
        torch=torch, run=run, batches=batches, state=state, root=tmp_path, monkeypatch=monkeypatch
    )


def _expected_batches(pairs, torch):
    order = torch.randperm(pairs.height, generator=torch.Generator().manual_seed(SEED)).tolist()
    queries, titles = pairs["query"].to_list(), pairs["title"].to_list()
    out = []
    for step in range(pairs.height // 32):
        rows = order[step * 32 : (step + 1) * 32]
        out.append((tuple(queries[i] for i in rows), tuple(titles[i] for i in rows)))
    return out, order


def _weights(path):
    from safetensors.numpy import load_file

    return load_file(str(path / "final" / "model.safetensors"))


def test_cut_and_resume_feeds_every_batch_once_in_order(harness):
    pairs, _ = harness.state["pairs"]
    expected, order = _expected_batches(pairs, harness.torch)

    assert harness.run("straight") is True
    straight = list(harness.batches)
    harness.batches.clear()

    assert harness.run("resumed", cut=4) is False  # stops after step 5 with a checkpoint
    first = list(harness.batches)
    harness.batches.clear()
    assert (harness.root / "resumed" / "ckpt.pt").exists()
    assert harness.run("resumed") is True
    second = list(harness.batches)

    assert straight == expected  # shuffle = the seeded permutation, drop_last = 12 full batches
    assert len(first) == 5 and first + second == expected  # no batch repeated or skipped
    seen = {i for step in range(N_STEPS) for i in order[step * 32 : (step + 1) * 32]}
    assert len(seen) == 32 * N_STEPS and set(order[32 * N_STEPS :]).isdisjoint(seen)

    loss_a = np.load(harness.root / "straight" / "losses.npy")
    loss_b = np.load(harness.root / "resumed" / "losses.npy")
    assert loss_a.shape == loss_b.shape == (N_STEPS,)
    np.testing.assert_allclose(loss_b, loss_a, rtol=1e-6, atol=0)
    wa, wb = _weights(harness.root / "straight"), _weights(harness.root / "resumed")
    assert wa.keys() == wb.keys()
    for name in wa:
        np.testing.assert_allclose(wb[name], wa[name], rtol=0, atol=1e-7, err_msg=name)

    summary = json.loads((harness.root / "resumed" / "train_summary.json").read_text("utf-8"))
    assert [(s["start_step"], s["end_step"]) for s in summary["sessions"]] == [(0, 5), (5, 12)]
    assert summary["steps"] == summary["steps_per_epoch"] == N_STEPS
    assert not (harness.root / "resumed" / "ckpt.pt").exists()


def test_resume_refuses_a_checkpoint_from_different_data(harness):
    assert harness.run("guard", cut=2) is False
    harness.state["pairs"] = _synthetic_pairs(flip_gain_row=11)
    with pytest.raises(RuntimeError, match="different config or data"):
        harness.run("guard")


def test_zero_elapsed_clock_still_saves_and_resumes_checkpoint(harness):
    harness.monkeypatch.setattr(l4.time, "monotonic", lambda: 0.0)
    assert harness.run("zero-clock", cut=2) is False
    checkpoint = harness.torch.load(harness.root / "zero-clock" / "ckpt.pt", weights_only=True)
    assert json.loads(checkpoint["sessions"])[-1]["it_s"] is None
    assert harness.run("zero-clock") is True
    summary = json.loads((harness.root / "zero-clock" / "train_summary.json").read_text())
    assert summary["steps"] == N_STEPS and summary["it_s"] is None


def test_finished_run_is_not_reused_for_a_different_config(harness):
    """Was a strict xfail (review finding); train() now compares fingerprints and refuses."""
    assert harness.run("done") is True
    summary_before = (harness.root / "done" / "train_summary.json").read_bytes()
    calls = []

    def changed(variant, n_holdout=400, subset_queries=None):
        calls.append(n_holdout)
        return _synthetic_pairs(flip_gain_row=3)

    harness.monkeypatch.setattr(l4, "training_pairs", changed)
    with pytest.raises(l4.MismatchError, match="different config or data"):
        harness.run("done", n_holdout=200)
    assert calls == [200]  # the new config was assembled and compared, not skipped
    assert (harness.root / "done" / "train_summary.json").read_bytes() == summary_before


def test_finished_run_refuses_a_precision_switch(harness):
    assert harness.run("prec") is True
    with pytest.raises(l4.MismatchError, match="Move the old directory away"):
        harness.run("prec", tf32=True)


def test_finished_run_is_reused_for_the_same_config(harness):
    assert harness.run("same") is True
    harness.batches.clear()
    assert harness.run("same") is True
    assert harness.batches == []  # nothing was retrained


def test_summary_and_sessions_record_code_hashes_beside_the_fingerprint(harness):
    assert harness.run("code", cut=4) is False
    assert harness.run("code") is True
    summary = json.loads((harness.root / "code" / "train_summary.json").read_text("utf-8"))
    package = pathlib.Path(l4.__file__).resolve().parent
    expected = {
        f"src/esci_search/{name}": hashlib.sha256((package / name).read_bytes()).hexdigest()
        for name in l4.CODE_FILES
    }
    assert summary["code_sha256"] == expected
    assert [s["code_sha256"] for s in summary["sessions"]] == [expected, expected]
    pairs, info = harness.state["pairs"]
    assert summary["fingerprint"] == l4.run_fingerprint(
        seed=SEED, info=info, pairs=pairs, stop_at=N_STEPS, tf32=False
    )


def test_full_variant_cannot_be_scored_on_dev_or_train_and_carve_not_on_train():
    for split in ("dev", "train"):
        with pytest.raises(ValueError, match="scores only"):
            l4.score("full", 1, [split])
    with pytest.raises(ValueError, match="scores only"):
        l4.score("carve", 1, ["train"])


# ------------------------------------------------------------------------------- data tests

RAW_EXAMPLES = config.raw_dir() / "shopping_queries_dataset_examples.parquet"
have_prepared = (config.prepared_dir() / "us_train_dev.parquet").exists() and (
    config.prepared_dir() / "us_products.parquet"
).exists()
needs_prepared = pytest.mark.skipif(not have_prepared, reason="prepared ESCI tables missing")
VARIANT_SEEDS = [(v, s) for v in ("carve", "full") for s in (1, 2, 3)]
RUN_FILES = (
    [("dev", "carve", s) for s in (1, 2, 3)]
    + [("test", "carve", s) for s in (1, 2, 3)]
    + [("test", "full", s) for s in (1, 2, 3)]
)


def _summary_or_skip(variant: str, seed: int) -> dict:
    path = l4.model_dir(variant, seed) / "train_summary.json"
    if not path.exists():
        pytest.skip(f"{variant}-s{seed} not trained yet")
    return json.loads(path.read_text(encoding="utf-8"))


def _run_or_skip(split: str, variant: str, seed: int):
    system = l4.system_name(variant, seed)
    path = runs.run_path("A", split, system)
    if not path.exists():
        pytest.skip(f"{system} {split}: run file not written yet")
    return path


@functools.cache
def _pairs(variant: str, n_holdout: int = 400):
    return l4.training_pairs(variant, n_holdout)


@functools.cache
def _texts(split: str) -> pl.DataFrame:
    """(query_id, product_id, query, product_title), joined here from the prepared tables."""
    prep = config.prepared_dir()
    if split == "test":
        rows = pl.read_parquet(
            prep / "us_test_candidates.parquet", columns=["query_id", "product_id", "query"]
        )
    else:
        rows = (
            pl.read_parquet(
                prep / "us_train_dev.parquet", columns=["query_id", "product_id", "query", "role"]
            )
            .filter(pl.col("role") == split)
            .drop("role")
        )
    products = pl.read_parquet(
        prep / "us_products.parquet", columns=["product_id", "product_title"]
    ).join(rows.select("product_id").unique(), on="product_id", how="semi")
    return rows.join(products, on="product_id", how="left")


@functools.cache
def _token_keys(split: str) -> pl.DataFrame:
    """A hash of each candidate's model input ids, from the carve-s1 checkpoint's tokenizer."""
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained(l4.model_dir("carve", 1) / "final")
    texts = _texts(split)
    ids = tok(
        [q.strip() for q in texts["query"].to_list()],
        [t.strip() for t in texts["product_title"].to_list()],
        truncation=True,
        max_length=512,
    )["input_ids"]
    keys = [hashlib.sha1(np.asarray(x, dtype=np.int32).tobytes()).hexdigest() for x in ids]
    return texts.select("query_id", "product_id").with_columns(pl.Series("key", keys))


@pytest.mark.data
@pytest.mark.skipif(not RAW_EXAMPLES.exists(), reason="raw examples file missing")
def test_readme_holdout_follows_the_raw_file_order():
    """train.py's holdout from the examples file itself, not from the prepared table's order."""
    pq = pytest.importorskip("pyarrow.parquet")
    model_selection = pytest.importorskip("sklearn.model_selection")
    # Non-label columns only: the raw file also holds the test labels, which are never read here.
    table = pq.read_table(
        RAW_EXAMPLES, columns=["query_id", "small_version", "product_locale", "split"]
    )
    qid = table.column("query_id").to_numpy()
    keep = (
        (table.column("small_version").to_numpy() == 1)
        & (np.asarray(table.column("split").to_pylist()) == "train")
        & (np.asarray(table.column("product_locale").to_pylist()) == "us")
    )
    q = qid[keep]
    _, first_index = np.unique(q, return_index=True)
    first_seen = q[np.sort(first_index)]  # pandas unique(): first-appearance order
    assert len(first_seen) == 20888
    _, expected = model_selection.train_test_split(
        first_seen, test_size=400 / len(first_seen), random_state=42
    )
    holdout = l4.readme_holdout(l4.readme_query_order(q), 400)
    assert holdout.tolist() == expected.tolist()

    def digest(ids) -> str:
        return hashlib.sha256(",".join(map(str, sorted(ids))).encode()).hexdigest()

    for variant, seed in VARIANT_SEEDS:
        data = _summary_or_skip(variant, seed)["data"]
        n = data["holdout_queries"]
        if n == 0:  # the no-holdout carve comparator (--n-holdout 0)
            assert variant == "carve" and data["holdout_sha256"] == digest([])
        else:  # the README draw of that size; 400 is the sklearn-checked set above
            expected_n = holdout if n == 400 else l4.readme_holdout(l4.readme_query_order(q), n)
            assert data["holdout_sha256"] == digest(expected_n.tolist())


@pytest.mark.data
@needs_prepared
@pytest.mark.parametrize("n_holdout", [400, 0])
def test_carve_never_trains_on_a_dev_query_string(n_holdout):
    pairs, _ = _pairs("carve", n_holdout)
    carve_ids = set(pairs["query_id"].unique().to_list())
    train = runs.candidates("train").select("query_id", "query_norm").unique()
    dev = runs.candidates("dev").select("query_id", "query_norm").unique()
    assert carve_ids <= set(train["query_id"].to_list())
    assert carve_ids.isdisjoint(dev["query_id"].to_list())
    carve_norm = set(train.filter(pl.col("query_id").is_in(list(carve_ids)))["query_norm"])
    assert carve_norm.isdisjoint(dev["query_norm"].to_list())


@pytest.mark.data
@needs_prepared
@pytest.mark.parametrize(("variant", "seed"), VARIANT_SEEDS)
def test_summary_fingerprint_matches_current_data_and_recipe(variant, seed):
    summary = _summary_or_skip(variant, seed)
    pairs, info = _pairs(variant, summary["data"]["holdout_queries"])
    steps = pairs.height // l4.RECIPE["batch_size"]
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "recipe": l4.RECIPE,
                "seed": seed,
                "info": info,
                "pairs": l4.pairs_digest(pairs),
                "stop_at": steps,
                "tf32": False,
                "model": l4.MODEL_ID,
                "revision": l4.MODEL_REVISION,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    assert summary["fingerprint"] == fingerprint
    # train() now calls run_fingerprint(); it must keep exactly this key set, or the finished
    # models would be refused as "different config or data".
    assert fingerprint == l4.run_fingerprint(
        seed=seed, info=info, pairs=pairs, stop_at=steps, tf32=False
    )
    assert summary["recipe"] == l4.RECIPE and summary["matmul_precision"] == "fp32 (ieee)"
    assert summary["data"]["roles"] == list(l4.VARIANTS[variant])


@pytest.mark.data
@pytest.mark.parametrize(("variant", "seed"), VARIANT_SEEDS)
def test_recorded_trajectory_is_one_complete_epoch(variant, seed):
    summary = _summary_or_skip(variant, seed)
    out = l4.model_dir(variant, seed)
    losses, norms = np.load(out / "losses.npy"), np.load(out / "grad_norms.npy")
    steps = summary["data"]["train_pairs"] // 32
    assert summary["steps"] == summary["steps_per_epoch"] == steps == len(losses) == len(norms)
    assert np.isfinite(losses).all() and (losses > 0).all() and (norms > 0).all()
    spans = [(s["start_step"], s["end_step"]) for s in summary["sessions"]]
    assert spans[0][0] == 0 and spans[-1][1] == steps
    assert all(a[1] == b[0] for a, b in itertools.pairwise(spans))  # contiguous: nothing redone
    assert not (out / "ckpt.pt").exists()


@pytest.mark.data
@needs_prepared
@pytest.mark.parametrize(("split", "variant", "seed"), RUN_FILES)
def test_run_file_coverage_sidecar_and_fp32_values(split, variant, seed):
    path = _run_or_skip(split, variant, seed)
    run = pl.read_parquet(path)
    side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    cand = runs.candidates(split).select("query_id", "product_id")
    assert run.schema == {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}
    assert run.height == cand.height and run["query_id"].n_unique() == cand["query_id"].n_unique()
    assert (
        run.select("query_id", "product_id")
        .sort("query_id", "product_id")
        .equals(cand.sort("query_id", "product_id"))
    )
    score = run["score"].to_numpy()
    assert np.isfinite(score).all() and -5.0 < score.min() and score.max() < 5.0
    assert (score.astype(np.float32).astype(np.float64) == score).all()  # fp32 logits
    low_bits = score.astype(np.float32).view(np.uint32) & 0xFFFF
    assert (low_bits == 0).mean() < 0.01  # not bf16- or fp16-rounded
    with open(path, "rb") as f:
        assert side["sha256"] == hashlib.sha256(f.read()).hexdigest()
    with open(l4.model_dir(variant, seed) / "final" / "model.safetensors", "rb") as f:
        assert side["model_ids"]["checkpoint_sha256"] == hashlib.sha256(f.read()).hexdigest()
    assert side["rung"] == l4.RUNG[variant] and side["seed"] == seed
    assert side.get("declared_exception") == (
        "anchor:readme-recipe-L4" if variant == "full" else None
    )


@pytest.mark.data
def test_full_anchor_has_only_test_run_files():
    assert not list((config.runs_dir() / "A" / "train").glob("L4*"))  # no in-sample scores
    assert not list((config.runs_dir() / "A" / "dev").glob("L4-readme-full*"))
    for seed in (1, 2, 3):
        assert not (l4.model_dir("full", seed) / "dev_check.json").exists()


@pytest.mark.data
@needs_prepared
@pytest.mark.parametrize(("split", "variant", "seed"), RUN_FILES)
def test_ties_only_between_token_identical_inputs(split, variant, seed):
    if not (l4.model_dir("carve", 1) / "final").exists():
        pytest.skip("carve-s1 tokenizer missing")
    run = pl.read_parquet(_run_or_skip(split, variant, seed))
    keyed = run.join(_token_keys(split), on=["query_id", "product_id"], how="inner")
    assert keyed.height == run.height
    # Identical model inputs always get identical scores ...
    spread = keyed.group_by("query_id", "key").agg(
        (pl.col("score").max() - pl.col("score").min()).alias("spread")
    )
    assert spread["spread"].max() == 0.0
    # ... and a tie between different inputs is a rare exact fp32 coincidence.
    tied = keyed.filter(pl.len().over("query_id", "score") > 1)
    mixed = tied.group_by("query_id", "score").agg(pl.col("key").n_unique().alias("n_inputs"))
    assert mixed.filter(pl.col("n_inputs") > 1).height <= 2


@pytest.mark.data
@needs_prepared
@pytest.mark.parametrize(("split", "variant", "seed"), RUN_FILES)
def test_fp32_cpu_recompute_inference_py_style(split, variant, seed):
    """Raw (unstripped) query and title, file-order batches, truncation=True: inference.py."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    run = pl.read_parquet(_run_or_skip(split, variant, seed))
    final = l4.model_dir(variant, seed) / "final"
    sample = _texts(split).sample(n=128, seed=0).join(run, on=["query_id", "product_id"])
    tok = transformers.AutoTokenizer.from_pretrained(final)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(final).eval()
    assert next(model.parameters()).dtype == torch.float32
    with torch.inference_mode():
        features = tok(
            sample["query"].to_list(),
            sample["product_title"].to_list(),
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        logits = model(**features).logits
    assert logits.dtype == torch.float32
    gap = np.abs(logits.view(-1).double().numpy() - sample["score"].to_numpy())
    assert gap.max() < 1e-5  # fp32 GPU vs fp32 CPU; TF32 or bf16 would show ~1e-3
