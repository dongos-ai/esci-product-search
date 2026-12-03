"""Rung L6 (the teacher) on CPU: label mapping, expected-gain scoring, the cross-fit assignment,
token encoding and dedupe, batch order, and resume bookkeeping with a tiny ModernBERT.

Agent-written (2026-10-28). Nothing here touches the GPU or the real checkpoint; the tiny model is
built from a ModernBertConfig, so no download is needed. One test is marked `data` (the ESCI files).
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from esci_search import cli, config, evaluator, leakage, runs
from esci_search import teacher as t

# ------------------------------------------------------------------------- labels and scores


def test_classes_and_gains_are_the_evaluators():
    assert t.CLASSES == evaluator.LABELS
    assert t.GAINS == evaluator.GAINS["linear_corrected"]
    assert t.class_gains().tolist() == [1.0, 0.1, 0.01, 0.0]


def test_class_index_maps_esci_labels_and_rejects_anything_else():
    assert t.class_index(["E", "S", "C", "I", "E"]).tolist() == [0, 1, 2, 3, 0]
    assert t.class_index(pl.Series(["I", "C"])).tolist() == [3, 2]
    for bad in (["E", "X"], ["e"], [None], ["Exact"]):
        with pytest.raises(ValueError):
            t.class_index(bad)


def test_expected_gain_is_the_probability_weighted_gain():
    big = 60.0
    certain = np.full((4, 4), -big)
    np.fill_diagonal(certain, big)
    np.testing.assert_allclose(t.expected_gain(certain), [1.0, 0.1, 0.01, 0.0], atol=1e-15)
    assert t.expected_gain(np.zeros((1, 4)))[0] == pytest.approx((1 + 0.1 + 0.01) / 4, abs=1e-15)

    rng = np.random.default_rng(0)
    x = rng.normal(scale=3, size=(200, 4))
    p = np.exp(x) / np.exp(x).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(t.expected_gain(x), p @ [1.0, 0.1, 0.01, 0.0], atol=1e-15)
    np.testing.assert_allclose(t.expected_gain(x + 7.5), t.expected_gain(x), atol=1e-15)
    assert t.expected_gain(x).dtype == np.float64

    # Raising the E logit raises the score; raising the I logit lowers it.
    up = x.copy()
    up[:, 0] += 0.5
    assert (t.expected_gain(up) > t.expected_gain(x)).all()
    down = x.copy()
    down[:, 3] += 0.5
    assert (t.expected_gain(down) < t.expected_gain(x)).all()


def test_expected_gain_rejects_bad_shapes_and_values():
    for bad in (np.zeros(4), np.zeros((2, 3)), np.array([[0.0, np.nan, 0.0, 0.0]])):
        with pytest.raises(ValueError):
            t.expected_gain(bad)


def test_float64_score_keeps_confident_exacts_apart():
    """The deviation in DEVIATIONS[0]: fp32 arithmetic ties two different confident Exacts."""
    logits = np.array([[18.0, 0.0, 0.0, 0.0], [20.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    s32 = t.expected_gain(logits, dtype=np.float32)
    s64 = t.expected_gain(logits)
    assert s32[0] == s32[1] == np.float32(1.0)
    assert s64[1] > s64[0]
    assert t.top2_margin(logits).tolist() == [18.0, 20.0]


# ------------------------------------------------------------------------------- cross-fitting


def _train_frame(n_queries: int = 60) -> pl.DataFrame:
    """A train-like frame: three candidates per query, the fold from the real fold_of."""
    rows = []
    for i in range(n_queries):
        q = f"Query number {i}"
        norm = " ".join(q.lower().split())
        for k in range(3):
            rows.append(
                {"query_id": i, "product_id": f"P{i}-{k}", "query": q, "query_norm": norm}
            )
    # one query typed twice under another id: identical normalized strings share a fold
    for k in range(2):
        rows.append(
            {
                "query_id": 1000,
                "product_id": f"T-{k}",
                "query": "QUERY  number 7",
                "query_norm": "query number 7",
            }
        )
    frame = pl.DataFrame(rows)
    return frame.with_columns(
        pl.col("query_norm").map_elements(runs.fold_of, return_dtype=pl.Int64).alias("fold")
    )


def test_fold_models_train_on_their_fold_and_score_the_other():
    frame = _train_frame()
    assert set(frame["fold"].unique()) == {0, 1}
    for variant, k in (("f0", 0), ("f1", 1)):
        assert t.fold_trained(variant) == k and t.fold_scored(variant) == 1 - k
        trained = t.training_rows(frame, variant)
        scored = t.xfit_rows(frame, variant)
        assert set(trained["fold"]) == {k} and set(scored["fold"]) == {1 - k}
        assert trained.height + scored.height == frame.height
        proof = leakage.assert_cross_fitted(
            scored.select("query_norm"), trained.select("query_norm")
        )
        assert proof["shared"] == 0 and proof["scored"] + proof["trained"] == 60
        with pytest.raises(leakage.LeakageError):  # scoring its own fold would leak
            leakage.assert_cross_fitted(trained.select("query_norm"), trained.select("query_norm"))
    assert t.training_rows(frame, "full").equals(frame)
    assert t.fold_trained("full") is None
    with pytest.raises(ValueError):
        t.fold_scored("full")


def test_every_train_row_is_scored_once_by_the_model_that_did_not_see_it():
    frame = _train_frame()
    halves = {v: t.xfit_rows(frame, v) for v in ("f0", "f1")}
    combined = pl.concat(halves.values()).sort("query_id", "product_id")
    assert combined.equals(frame.sort("query_id", "product_id"))
    for variant, half in halves.items():
        assert set(half["fold"].map_elements(t.scorer_of_fold, return_dtype=pl.String)) == {
            variant
        }
    twin = frame.filter(pl.col("query_norm") == "query number 7")
    assert twin["fold"].n_unique() == 1 and twin["query_id"].n_unique() == 2
    with pytest.raises(ValueError):
        t.scorer_of_fold(2)


def test_queries_sha256_names_a_set_not_a_sequence():
    assert t.queries_sha256(["b", "a", "a"]) == t.queries_sha256(["a", "b"])
    assert t.queries_sha256(["a"]) != t.queries_sha256(["a", "b"])


# ------------------------------------------------------------------------- names and refusals


def test_names_rungs_paths_and_score_splits(monkeypatch, tmp_path):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    assert t.system_name("full") == "L6-teacher"
    assert t.system_name("f1") == "L6-teacher-f1"
    assert t.system_name("full", epochs=2) == "L6-teacher-e2"
    assert t.xfit_system() == "L6-teacher-xfit" and t.xfit_system(2) == "L6-teacher-xfit-e2"
    assert t.RUNG == {"full": "L6", "f0": "L6-fold", "f1": "L6-fold"} and t.XFIT_RUNG == "L6-xfit"
    assert t.model_dir("f0") == config.models_dir() / "L6" / "f0"
    assert t.model_dir("full", smoke=True, tag="x").name == "smoke-full-x"
    assert t.logits_path("full", "dev") == tmp_path / "artifacts" / "teacher" / "full" / (
        "dev_logits.parquet"
    )
    assert t.SCORE_SPLITS == {"full": ("dev", "test"), "f0": ("train", "dev"), "f1": ("train", "dev")}
    with pytest.raises(ValueError):
        t.system_name("f2")
    with pytest.raises(ValueError, match="only the fold models score train"):
        t.score("full", ["train"])
    with pytest.raises(ValueError):
        t.score("f0", ["test"])


def test_train_refuses_smoke_options_and_other_max_lens_outside_smoke():
    with pytest.raises(ValueError):
        t.train("full", max_steps=10)
    with pytest.raises(ValueError):
        t.train("full", max_len=300)
    with pytest.raises(ValueError):
        t.train("full", sampler="sorted")


def test_gpu_refusals_are_classified():
    log = []
    assert t._gpu_refused(RuntimeError("GPU busy: lock held for more than 1 min"), log.append) is False
    for message in ("GPU held by another session per ledger: 'grpo'", "GPU preflight: 9000 MiB"):
        with pytest.raises(t.GpuUnavailable):
            t._gpu_refused(RuntimeError(message), log.append)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        t._gpu_refused(RuntimeError("CUDA out of memory"), log.append)


def test_cli_exit_codes(monkeypatch, capsys):
    def unavailable(*args, **kwargs):
        raise t.GpuUnavailable("GPU held by another session per ledger: 'grpo'")

    monkeypatch.setattr(t, "score", unavailable)
    assert cli.main(["teacher", "score", "--variant", "full"]) == 3
    assert "GPU UNAVAILABLE" in capsys.readouterr().out
    assert "PARTIAL" not in capsys.readouterr().out

    def mismatch(*args, **kwargs):
        raise t.MismatchError("another checkpoint")

    monkeypatch.setattr(t, "score", mismatch)
    assert cli.main(["teacher", "score", "--variant", "full"]) == 2
    monkeypatch.setattr(t, "score", lambda *a, **k: False)
    assert cli.main(["teacher", "score", "--variant", "f0", "--splits", "train"]) == 0
    assert capsys.readouterr().out.startswith("PARTIAL")


# ----------------------------------------------------------------------------------- tokens


class CharTokenizer:
    """The call signature encode_pairs uses: [CLS]=1 q [SEP]=2 d [SEP]=2, one id per character,
    longest_first truncation (the longer side loses its last token first)."""

    pad_token_id = 0
    model_max_length = 24

    def _ids(self, s: str) -> list[int]:
        return [3 + ord(c) % 60 for c in s]

    def __call__(self, qs, ds, truncation=False, max_length=None, return_attention_mask=False):
        out = []
        for q, d in zip(qs, ds, strict=True):
            a, b = self._ids(q), self._ids(d)
            if truncation:
                while len(a) + len(b) + 3 > max_length:
                    (a if len(a) > len(b) else b).pop()
            out.append([1, *a, 2, *b, 2])
        return {"input_ids": out}


def test_encode_pairs_truncates_like_the_tokenizer_and_keeps_full_lengths():
    tok = CharTokenizer()
    queries = ["ab", "abc", "a", "abcdefghijklmnop"]
    docs = ["xyz", "x" * 40, "", "y" * 30]
    enc = t.encode_pairs(tok, queries, docs, max_len=16, chunk=3)
    reference = tok(queries, docs, truncation=True, max_length=16)["input_ids"]
    assert [enc.row(i).tolist() for i in range(len(enc))] == reference
    assert enc.full_len.tolist() == [len(q) + len(d) + 3 for q, d in zip(queries, docs)]
    assert enc.lengths.tolist() == [8, 16, 4, 16]
    assert (enc.full_len > 16).tolist() == [False, True, False, True]
    assert enc.ids.dtype == np.uint16 and enc.offsets[-1] == len(enc.ids)
    stats = t.truncation_stats(enc, np.arange(4), 16)
    assert stats["truncated_share"] == 0.5 and stats["tokens_kept_share"] < 1


def test_collate_right_pads_with_a_mask():
    enc = t.Encoded(np.array([1, 5, 2, 1, 6, 7, 2], dtype=np.uint16), np.array([0, 3, 7]), [3, 4])
    ids, mask = t.collate(enc, np.array([1, 0]), pad_id=9)
    assert ids.tolist() == [[1, 6, 7, 2], [1, 5, 2, 9]]
    assert mask.tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]
    with pytest.raises(ValueError):
        t.Encoded(np.array([1, 2], dtype=np.uint16), np.array([0, 3]), [3])


def test_distinct_inputs_merge_identical_token_rows_whatever_the_order():
    tok = CharTokenizer()
    queries = ["q", "q", "r", "q", "q"]
    docs = ["same doc", "other", "same doc", "same doc", "other"]
    enc = t.encode_pairs(tok, queries, docs, max_len=64)
    reps, inverse = t.distinct_inputs(enc, np.arange(5))
    assert len(reps) == 3
    assert inverse[0] == inverse[3] and inverse[1] == inverse[4]
    assert len({inverse[0], inverse[1], inverse[2]}) == 3
    for i in range(5):
        assert enc.key(int(reps[inverse[i]])) == enc.key(i)
    lengths = enc.lengths[reps]
    assert (np.diff(lengths) <= 0).all()  # longest first
    shuffled = np.array([4, 2, 0, 3, 1])
    reps2, inverse2 = t.distinct_inputs(enc, shuffled)
    assert [enc.key(int(r)) for r in reps2] == [enc.key(int(r)) for r in reps]
    assert [enc.key(int(reps2[g])) for g in inverse2] == [enc.key(int(r)) for r in shuffled]


# ---------------------------------------------------------------------------------- batches


@pytest.mark.parametrize("sampler", t.SAMPLERS)
def test_batch_order_covers_every_row_once_per_epoch(sampler):
    rng = np.random.default_rng(3)
    lengths = rng.integers(5, 300, size=1003)
    batches = t.batch_order(lengths, 32, seed=1, epochs=2, sampler=sampler, megabatch=4)
    per_epoch = len(batches) // 2
    for epoch in (batches[:per_epoch], batches[per_epoch:]):
        seen = np.concatenate(epoch)
        assert sorted(seen.tolist()) == list(range(1003))
    assert all(1 <= len(b) <= 32 for b in batches)
    assert not np.array_equal(np.concatenate(batches[:per_epoch]), np.concatenate(batches[per_epoch:]))
    again = t.batch_order(lengths, 32, seed=1, epochs=2, sampler=sampler, megabatch=4)
    assert t.order_sha256(again) == t.order_sha256(batches)
    other = t.batch_order(lengths, 32, seed=2, epochs=2, sampler=sampler, megabatch=4)
    assert t.order_sha256(other) != t.order_sha256(batches)


def test_grouped_batches_are_length_sorted_within_each_megabatch():
    rng = np.random.default_rng(4)
    lengths = rng.integers(5, 300, size=640)
    batches = t.batch_order(lengths, 32, seed=1, sampler="grouped", megabatch=5)
    for m in range(0, len(batches), 5):
        flat = np.concatenate(batches[m : m + 5])
        assert (np.diff(lengths[flat]) <= 0).all()
    # each batch pads to its own longest row, far below the global max
    random = t.batch_order(lengths, 32, seed=1, sampler="random")
    padded = sum(lengths[b].max() * len(b) for b in batches)
    padded_random = sum(lengths[b].max() * len(b) for b in random)
    assert padded < 0.75 * padded_random


def test_warmup_is_six_percent_rounded_up():
    assert t.warmup_steps(10541) == 633 and t.warmup_steps(100) == 6 and t.warmup_steps(1) == 1


# ------------------------------------------------------------------------- the tiny model


def _tiny_model(seed: int):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.ModernBertConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        max_position_embeddings=64,
        local_attention=8,
        layer_types=["full_attention", "sliding_attention", "full_attention"],
        classifier_pooling="mean",
        num_labels=4,
        pad_token_id=0,
        bos_token_id=1,
        cls_token_id=1,
        eos_token_id=2,
        sep_token_id=2,
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    return transformers.ModernBertForSequenceClassification(cfg).float()


def _tiny_data(n: int = 40, seed: int = 5):
    rng = np.random.default_rng(seed)
    rows = [[1, *rng.integers(3, 64, size=int(k)).tolist(), 2] for k in rng.integers(2, 20, n)]
    lengths = np.array([len(r) for r in rows])
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    enc = t.Encoded(np.concatenate(rows).astype(np.uint16), offsets, lengths)
    labels = rng.integers(0, 4, size=n)
    return enc, labels


class StepBudget:
    """A budget that expires once training reaches a given step."""

    def __init__(self, state, at: int):
        self.state, self.at = state, at

    def expired(self) -> bool:
        return self.state.step >= self.at


def _fresh(seed, total, enc):
    model = _tiny_model(seed)
    optimizer = t.make_optimizer(model)
    scheduler = t.make_scheduler(optimizer, total)
    state = t.new_state(total, "cpu")
    return model, optimizer, scheduler, state


def test_optimizer_skips_decay_on_one_dimensional_parameters():
    model = _tiny_model(0)
    optimizer = t.make_optimizer(model)
    groups = optimizer.param_groups
    assert [g["weight_decay"] for g in groups] == [t.WEIGHT_DECAY, 0.0]
    assert all(p.ndim >= 2 for p in groups[0]["params"])
    assert all(p.ndim < 2 for p in groups[1]["params"]) and groups[1]["params"]
    assert groups[0]["lr"] == t.LR
    t.make_scheduler(optimizer, 100)
    assert groups[0]["lr"] == 0.0  # warmup starts at zero when its scheduler is attached
    assert t.make_optimizer(model).defaults["lr"] == t.LR


def test_stopped_and_resumed_training_equals_one_uninterrupted_run(tmp_path):
    torch = pytest.importorskip("torch")
    enc, labels = _tiny_data()
    batches = t.batch_order(enc.lengths, 4, seed=1, epochs=1, sampler="grouped", megabatch=2)
    total = len(batches)

    model, opt, sched, state = _fresh(7, total, enc)
    assert t.train_steps(
        model, enc, labels, batches, state, stop_at=total, optimizer=opt, scheduler=sched,
        pad_id=0, amp=False, log_every=0,
    )  # fmt: skip
    reference = {k: v.clone() for k, v in model.state_dict().items()}
    reference_losses = state.losses.clone()

    ckpt = tmp_path / "ckpt.pt"
    model, opt, sched, state = _fresh(7, total, enc)
    stop = 4
    saved = []

    def checkpoint():
        t.save_checkpoint(
            ckpt, fingerprint="fp", model=model, optimizer=opt, scheduler=sched, state=state,
            session={"end_step": state.step},
        )  # fmt: skip
        saved.append(state.step)

    finished = t.train_steps(
        model, enc, labels, batches, state, stop_at=total, optimizer=opt, scheduler=sched,
        pad_id=0, amp=False, budget=StepBudget(state, stop), checkpoint=checkpoint, log_every=0,
    )  # fmt: skip
    assert finished is False and saved == [stop] and state.step == stop
    assert not ckpt.with_name("ckpt.pt.part").exists()
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert raw["step"] == stop and len(raw["losses"]) == stop

    # A new process: another seed's weights, a fresh optimizer and scheduler, then the checkpoint.
    model, opt, sched, state = _fresh(99, total, enc)
    with pytest.raises(t.MismatchError):
        t.load_checkpoint(
            ckpt, fingerprint="other", model=model, optimizer=opt, scheduler=sched, state=state
        )
    t.load_checkpoint(ckpt, fingerprint="fp", model=model, optimizer=opt, scheduler=sched, state=state)
    assert state.step == stop and state.sessions == [{"end_step": stop}]
    assert torch.equal(state.losses[:stop], reference_losses[:stop])
    assert sched.last_epoch == stop
    assert t.train_steps(
        model, enc, labels, batches, state, stop_at=total, optimizer=opt, scheduler=sched,
        pad_id=0, amp=False, log_every=0,
    )  # fmt: skip
    resumed = model.state_dict()
    assert all(torch.equal(resumed[k], reference[k]) for k in reference)
    assert torch.equal(state.losses, reference_losses)


def test_expired_budget_before_the_first_step_trains_nothing():
    enc, labels = _tiny_data(n=8)
    batches = t.batch_order(enc.lengths, 4, seed=1)
    model, opt, sched, state = _fresh(7, len(batches), enc)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    calls = []
    assert not t.train_steps(
        model, enc, labels, batches, state, stop_at=len(batches), optimizer=opt, scheduler=sched,
        pad_id=0, amp=False, budget=StepBudget(state, 0), checkpoint=lambda: calls.append(1),
    )  # fmt: skip
    assert state.step == 0 and calls == []
    import torch

    assert all(torch.equal(model.state_dict()[k], v) for k, v in before.items())


def test_identical_inputs_get_identical_scores_across_batches():
    model = _tiny_model(3).eval()
    tok = CharTokenizer()
    queries = ["usb cable"] * 3 + ["q"] * 20
    docs = ["anker cable"] * 3 + [f"doc {i} " * (i % 5 + 1) for i in range(20)]
    out = t.score_pairs(model, tok, queries, docs, max_len=24, batch_tokens=40, max_batch=3)
    assert out.logits.dtype == np.float32 and out.score.dtype == np.float64
    assert out.logits.shape == (23, 4) and out.n_distinct_inputs == 21
    assert np.array_equal(out.logits[0], out.logits[1]) and out.score[0] == out.score[2]
    np.testing.assert_allclose(out.score, t.expected_gain(out.logits), rtol=0, atol=0)
    alone = t.score_pairs(model, tok, queries[:1], docs[:1], max_len=24)
    np.testing.assert_allclose(alone.logits[0], out.logits[0], atol=1e-5)
    with pytest.raises(ValueError, match="model_max_length"):
        tok.model_max_length = 8192
        t.score_pairs(model, tok, queries, docs)


def test_padding_check_reports_float_noise_only():
    model = _tiny_model(3).eval()
    enc, _ = _tiny_data(n=30)
    reps, _ = t.distinct_inputs(enc, np.arange(len(enc)))
    batched = t.forward_logits(model, enc, reps, pad_id=0, batch_tokens=200, max_batch=8)
    check = t.padding_check(model, enc, reps, batched, pad_id=0, n=10)
    assert check["n_pairs"] == 10 and check["max_abs_logit_diff"] < 1e-5


def test_within_query_ties_separate_identical_inputs_from_model_ties():
    q = np.array([1, 1, 1, 2, 2])
    s = np.array([0.5, 0.5, 0.2, 0.7, 0.7])
    k = np.array([0, 0, 1, 2, 3])
    ties = t.within_query_ties(q, s, k)
    assert ties == {"tied_groups": 2, "tied_rows": 4, "tied_groups_with_different_inputs": 1}


# ------------------------------------------------------------------------------------ data

have_prepared = (config.prepared_dir() / "us_products.parquet").exists()


@pytest.mark.data
@pytest.mark.skipif(not have_prepared, reason="prepared ESCI tables missing")
def test_split_pairs_cover_dev_and_the_folds_partition_train():
    dev = t.split_pairs("dev")
    judged = runs.candidates("dev").select("query_id", "product_id")
    assert dev.height == judged.height
    assert dev.join(judged, on=["query_id", "product_id"], how="anti").height == 0
    assert dev["row"].to_list() == list(range(dev.height))
    assert set(dev["label"].unique()) <= {0, 1, 2, 3} and dev["doc"].null_count() == 0
    train = runs.candidates("train").select("query_norm").unique()
    folds = train.with_columns(
        pl.col("query_norm").map_elements(runs.fold_of, return_dtype=pl.Int64).alias("fold")
    )
    f0 = set(folds.filter(pl.col("fold") == 0)["query_norm"])
    f1 = set(folds.filter(pl.col("fold") == 1)["query_norm"])
    assert f0 and f1 and not (f0 & f1) and len(f0) + len(f1) == train.height
    meta = json.dumps({"f0": len(f0), "f1": len(f1)})
    assert meta
