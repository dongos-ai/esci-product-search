"""Rung L4 data assembly (pairs, gains, the README holdout), optimizer equivalence, and the
guards that stop a finished model or run file from being reused for another config, on CPU.

Agent-written (2026-10-28). Nothing here trains a model or touches the GPU.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import types

import numpy as np
import polars as pl
import pytest

from esci_search import config, runs
from esci_search import finetune_l4 as l4


def _judgments() -> pl.DataFrame:
    """Six queries: 1-4 in role=train, 5-6 in role=dev, three products each, all four labels."""
    rows = []
    labels = ["E", "S", "C", "I", "E", "I"]
    for q in range(1, 7):
        role = "train" if q <= 4 else "dev"
        for k in range(3):
            rows.append(
                {
                    "query_id": q,
                    "query": f"  query {q} ",
                    "product_id": f"P{q}{k}",
                    "esci_label": labels[(q + k) % 6],
                    "role": role,
                }
            )
    return pl.DataFrame(rows)


def _titles(judgments: pl.DataFrame) -> pl.DataFrame:
    ids = judgments["product_id"].unique().sort()
    return pl.DataFrame({"product_id": ids, "product_title": [f"\ttitle {p}  " for p in ids]})


def test_gain_table_is_train_py():
    assert l4.GAINS == {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def test_carve_and_full_drop_the_holdout_and_keep_their_roles():
    j = _judgments()
    holdout = np.array([2, 5])
    carve = l4.assemble_pairs(j, _titles(j), roles=l4.VARIANTS["carve"], holdout=holdout)
    full = l4.assemble_pairs(j, _titles(j), roles=l4.VARIANTS["full"], holdout=holdout)
    assert sorted(carve["query_id"].unique()) == [1, 3, 4]
    assert sorted(full["query_id"].unique()) == [1, 3, 4, 6]
    assert carve.height == 9 and full.height == 12
    # carve is the full anchor's training set minus the dev-role queries
    assert carve.equals(full.filter(pl.col("query_id") <= 4))


def test_pairs_have_gains_stripped_text_and_a_fixed_order():
    j = _judgments()
    pairs = l4.assemble_pairs(j, _titles(j), roles=("train", "dev"), holdout=[])
    expected = j.with_columns(pl.col("esci_label").replace_strict(l4.GAINS).alias("gain"))
    merged = pairs.join(
        expected.select("query_id", "product_id", "gain"), on=["query_id", "product_id"]
    )
    assert merged.height == 18
    assert (merged["gain"] == merged["gain_right"]).all()
    assert set(pairs["gain"].unique()) == {1.0, 0.1, 0.01, 0.0}
    assert pairs["query"][0] == "query 1" and pairs["title"][0] == "title P10"
    assert pairs.select("query_id", "product_id").equals(
        pairs.select("query_id", "product_id").sort("query_id", "product_id")
    )
    assert not pairs.select(pl.struct("query_id", "product_id").is_duplicated().any()).item()


def test_unknown_label_and_missing_title_are_errors():
    j = _judgments()
    with pytest.raises(pl.exceptions.InvalidOperationError):
        l4.assemble_pairs(
            j.with_columns(pl.lit("X").alias("esci_label")),
            _titles(j),
            roles=("train",),
            holdout=[],
        )
    with pytest.raises(ValueError, match="no product title"):
        l4.assemble_pairs(j, _titles(j).head(5), roles=("train",), holdout=[])


def test_readme_query_order_is_sorted_unique():
    assert l4.readme_query_order([9, 3, 3, 7, 1, 9]).tolist() == [1, 3, 7, 9]


def test_holdout_is_frozen():
    """Guards the legacy RandomState stream even where sklearn is not installed."""
    ids = np.arange(20888)
    h400 = l4.readme_holdout(ids, 400)
    assert len(h400) == 400 and len(set(h400.tolist())) == 400
    assert h400[:8].tolist() == [3128, 8157, 6682, 11526, 7477, 16611, 14049, 6478]
    assert int(h400.sum()) == 4198474
    # train.py's default 200 is a prefix of the launch script's 400: same permutation
    assert l4.readme_holdout(ids, 200).tolist() == h400[:200].tolist()


@pytest.mark.parametrize(
    ("n", "k"), [(20888, 400), (20888, 200), (16820, 400), (1000, 37), (25, 7), (100, 7)]
)
def test_holdout_matches_sklearn_train_test_split(n, k):
    model_selection = pytest.importorskip("sklearn.model_selection")
    ids = np.arange(1, n + 1) * 3  # any ordered ids
    _, expected = model_selection.train_test_split(ids, test_size=k / n, random_state=42)
    got = l4.readme_holdout(ids, k)
    assert got.tolist() == expected.tolist()  # same items in the same order
    assert len(got) == math.ceil(k / n * n)  # (25, 7) and (100, 7) round up to 8


def test_holdout_rejects_bad_sizes():
    with pytest.raises(ValueError):
        l4.readme_holdout(np.arange(10), 10)


def test_holdout_zero_means_none_and_only_for_carve():
    ids = np.arange(1, 101)
    assert l4.select_holdout(ids, 0, "carve").tolist() == []
    with pytest.raises(ValueError, match="carve comparator only"):
        l4.select_holdout(ids, 0, "full")
    for variant in ("carve", "full"):
        assert l4.select_holdout(ids, 7, variant).tolist() == l4.readme_holdout(ids, 7).tolist()


def test_deviations_describe_the_holdout_actually_used():
    assert l4.deviations(400) == l4.DEVIATIONS
    for n, opening in ((0, "Holdout: none"), (200, "Holdout: 200 queries")):
        listed = l4.deviations(n)
        changed = [i for i, (a, b) in enumerate(zip(l4.DEVIATIONS, listed)) if a != b]
        assert len(listed) == len(l4.DEVIATIONS) and len(changed) == 2  # holdout + carve notes
        assert listed[changed[0]].startswith(opening)
        assert not any("400-query set" in d for d in listed)
    # The default carve note discloses the comparator handicap.
    assert any(d.startswith("Carve variant") and "2.0%" in d for d in l4.DEVIATIONS)


def test_run_fingerprint_keeps_its_key_set():
    """The finished models store this hash; a new key would refuse them all."""
    j = _judgments()
    pairs = l4.assemble_pairs(j, _titles(j), roles=("train",), holdout=[])
    info = {"variant": "carve", "train_pairs": pairs.height}
    payload = {
        "recipe": l4.RECIPE,
        "seed": 3,
        "info": info,
        "pairs": l4.pairs_digest(pairs),
        "stop_at": 0,
        "tf32": False,
        "model": l4.MODEL_ID,
        "revision": l4.MODEL_REVISION,
    }
    expected = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    got = l4.run_fingerprint(seed=3, info=info, pairs=pairs, stop_at=0, tf32=False)
    assert got == expected
    assert l4.run_fingerprint(seed=3, info=info, pairs=pairs, stop_at=0, tf32=True) != expected


def test_names_rungs_and_splits():
    assert l4.system_name("carve", 2) == "L4-readme-s2"
    assert l4.system_name("full", 3) == "L4-readme-full-s3"
    assert l4.RUNG == {"carve": "L4", "full": "L4-anchor"}
    assert l4.SCORE_SPLITS["full"] == ("test",)  # the anchor trained on the dev queries


def _tiny():
    """A float64 module with BERT-shaped parameter names, so the no_decay substrings apply."""
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = torch.nn.Linear(6, 4)
            self.LayerNorm = torch.nn.LayerNorm(4)

    return Tiny().double()


def test_optimizer_groups_follow_the_old_no_decay_list():
    model = _tiny()
    opt = l4.make_optimizer(model)
    names = {id(p): n for n, p in model.named_parameters()}
    decay = sorted(names[id(p)] for p in opt.param_groups[0]["params"])
    no_decay = sorted(names[id(p)] for p in opt.param_groups[1]["params"])
    assert decay == ["dense.weight"]
    assert no_decay == ["LayerNorm.bias", "LayerNorm.weight", "dense.bias"]
    assert (
        opt.param_groups[0]["weight_decay"] == 0.01 and opt.param_groups[1]["weight_decay"] == 0.0
    )


def _transformers_416_adamw_step(groups, state, lr, betas=(0.9, 0.999), eps=1e-6):
    """transformers 4.16.2 AdamW.step (correct_bias=True), copied loop for loop."""
    for params, weight_decay in groups:
        for p in params:
            st = state.setdefault(id(p), {"step": 0, "m": p.grad * 0, "v": p.grad * 0})
            st["step"] += 1
            st["m"].mul_(betas[0]).add_(p.grad, alpha=1.0 - betas[0])
            st["v"].mul_(betas[1]).addcmul_(p.grad, p.grad, value=1.0 - betas[1])
            denom = st["v"].sqrt().add_(eps)
            step_size = (
                lr * math.sqrt(1.0 - betas[1] ** st["step"]) / (1.0 - betas[0] ** st["step"])
            )
            p.data.addcdiv_(st["m"], denom, value=-step_size)
            if weight_decay > 0.0:
                p.data.add_(p.data, alpha=-lr * weight_decay)


def _run_both(steps: int, legacy_eps: bool):
    torch = pytest.importorskip("torch")
    import transformers

    torch.manual_seed(0)
    ours, ref = _tiny(), _tiny()
    ref.load_state_dict(ours.state_dict())
    opt = l4.make_optimizer(ours)
    sched = transformers.get_linear_schedule_with_warmup(
        opt, num_warmup_steps=20, num_training_steps=steps
    )
    ref_groups = [
        ([ref.dense.weight], 0.01),
        ([ref.dense.bias, ref.LayerNorm.weight, ref.LayerNorm.bias], 0.0),
    ]
    start = {n: p.detach().clone() for n, p in ref.named_parameters()}
    state: dict = {}
    gen = torch.Generator().manual_seed(1)
    for t in range(1, steps + 1):
        lr = opt.param_groups[0]["lr"]  # the scheduled lr for this step, shared by both
        for (_, p), (_, q) in zip(ours.named_parameters(), ref.named_parameters()):
            g = (
                torch.randn(p.shape, generator=gen, dtype=torch.float64) * 1e-6
            )  # BERT-sized grads, near eps
            p.grad, q.grad = g.clone(), g.clone()
        if legacy_eps:
            l4.set_legacy_eps(opt, t)
        opt.step()
        sched.step()
        _transformers_416_adamw_step(ref_groups, state, lr)
    moved = max((q.detach() - start[n]).abs().max().item() for n, q in ref.named_parameters())
    gaps = {
        n: (p.detach() - q.detach()).abs().max().item()
        for (n, p), (_, q) in zip(ours.named_parameters(), ref.named_parameters())
    }
    return gaps, moved


def test_torch_adamw_with_legacy_eps_equals_transformers_416_adamw():
    gaps, moved = _run_both(steps=200, legacy_eps=True)
    assert moved > 1e-6
    # No-decay parameters: the same arithmetic up to float64 rounding.
    assert max(gaps["dense.bias"], gaps["LayerNorm.weight"], gaps["LayerNorm.bias"]) <= 1e-14
    # Decayed weights also differ by the order of the decay multiply, lr*wd*update per step
    # (measured 1.3e-12 against a 2.6e-5 total move).
    assert gaps["dense.weight"] <= 1e-6 * moved


def test_plain_torch_adamw_would_not_match():
    gaps, moved = _run_both(steps=200, legacy_eps=False)
    assert max(gaps.values()) > 1e-3 * moved  # eps placement matters when gradients are near 1e-6


# ----------------------------------------------------------- score(): what counts as done


class _ReachedGpuLock(Exception):
    """Raised by the stand-in lock: score() passed its checks and would now score."""


@pytest.fixture
def fake_trained(monkeypatch, tmp_path):
    """A carve-s1 'model' and its run files under a temporary ESCI_DATA. No GPU, no parquet."""
    from esci_search import gpu

    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    out = l4.model_dir("carve", 1)
    (out / "final").mkdir(parents=True)
    (out / "final" / "model.safetensors").write_bytes(b"weights v1")
    sha = hashlib.sha256(b"weights v1").hexdigest()
    (out / "train_summary.json").write_text(
        json.dumps({"final_weights_sha256": sha, "fingerprint": "f" * 64}), encoding="utf-8"
    )
    lock_calls = []

    @contextlib.contextmanager
    def lock(job, **kwargs):
        lock_calls.append(kwargs)
        raise _ReachedGpuLock(job)
        yield  # unreachable; makes this a generator

    monkeypatch.setattr(gpu, "lock", lock)

    def write_run(split, checkpoint_sha256=sha, sidecar=True):
        path = runs.run_path("A", split, "L4-readme-s1")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stand-in run file")
        if sidecar:
            meta = {"model_ids": {"checkpoint_sha256": checkpoint_sha256}}
            path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")

    return types.SimpleNamespace(out=out, sha=sha, write_run=write_run, lock_calls=lock_calls)


def test_score_keeps_run_files_from_this_checkpoint(fake_trained):
    fake_trained.write_run("dev")
    fake_trained.write_run("test")
    assert l4.score("carve", 1) is True
    assert fake_trained.lock_calls == []  # nothing to score, so the GPU is never asked for


def test_score_refuses_run_files_from_another_checkpoint(fake_trained):
    fake_trained.write_run("dev")
    fake_trained.write_run("test", checkpoint_sha256="0" * 64)
    with pytest.raises(l4.MismatchError, match="the test run file"):
        l4.score("carve", 1)
    assert fake_trained.lock_calls == []
    with pytest.raises(_ReachedGpuLock):  # --force rescores, both splits
        l4.score("carve", 1, force=True)
    assert fake_trained.lock_calls[-1]["expected_minutes"] == 1.5 * 2


def test_score_treats_a_run_file_without_sidecar_as_foreign(fake_trained):
    fake_trained.write_run("dev", sidecar=False)
    with pytest.raises(l4.MismatchError, match="the dev run file"):
        l4.score("carve", 1, ["dev"])


def test_score_scores_only_the_missing_splits(fake_trained):
    fake_trained.write_run("dev")
    with pytest.raises(_ReachedGpuLock):
        l4.score("carve", 1)
    assert fake_trained.lock_calls[-1]["expected_minutes"] == 1.5  # test only


def test_score_refuses_weights_the_summary_does_not_describe(fake_trained):
    (fake_trained.out / "final" / "model.safetensors").write_bytes(b"weights v2")
    for force in (False, True):  # --force does not override this one
        with pytest.raises(l4.MismatchError, match="is not the checkpoint"):
            l4.score("carve", 1, force=force)
    assert fake_trained.lock_calls == []


# ------------------------------------------------------------------------------ real data

have_prepared = (config.prepared_dir() / "us_train_dev.parquet").exists() and (
    config.prepared_dir() / "us_products.parquet"
).exists()
needs_prepared = pytest.mark.skipif(
    not have_prepared, reason="prepared ESCI tables missing (esci data prepare)"
)
RAW_EXAMPLES = config.raw_dir() / "shopping_queries_dataset_examples.parquet"


@pytest.mark.data
@needs_prepared
@pytest.mark.skipif(not RAW_EXAMPLES.exists(), reason="raw examples file missing")
def test_readme_holdout_on_the_real_pool():
    """train.py's input order, read from the raw examples file (non-label columns only).

    Not from the prepared table: data.prepare builds it with a polars join that does not promise
    to keep the file's row order, so that table cannot witness the order train.py saw.
    """
    pq = pytest.importorskip("pyarrow.parquet")
    pc = pytest.importorskip("pyarrow.compute")
    model_selection = pytest.importorskip("sklearn.model_selection")
    table = pq.read_table(
        RAW_EXAMPLES, columns=["query_id", "small_version", "product_locale", "split"]
    )
    keep = pc.and_(
        pc.and_(pc.equal(table["small_version"], 1), pc.equal(table["split"], "train")),
        pc.equal(table["product_locale"], "us"),
    )
    q = table["query_id"].to_numpy()[keep.to_numpy(zero_copy_only=False)]
    assert (np.diff(q) >= 0).all()  # the rows are non-decreasing in query_id, so ...
    first_seen = pl.Series(q).unique(maintain_order=True).to_numpy()  # pandas unique() order
    assert np.array_equal(first_seen, l4.readme_query_order(q))  # ... first-seen = ascending
    assert len(first_seen) == 20888
    _, expected = model_selection.train_test_split(
        first_seen, test_size=400 / len(first_seen), random_state=42
    )
    holdout = l4.readme_holdout(l4.readme_query_order(q), 400)
    assert holdout.tolist() == expected.tolist()
    train_ids = set(runs.candidates("train")["query_id"].unique().to_list())
    assert sum(h in train_ids for h in holdout.tolist()) == 336  # the other 64 are dev-role queries


@pytest.mark.data
@needs_prepared
def test_carve_without_holdout_trains_on_every_role_train_query():
    pairs, info = l4.training_pairs("carve", n_holdout=0)
    train = runs.candidates("train")
    assert info["holdout_queries"] == 0 and info["holdout_by_role"] == {}
    assert info["train_queries"] == train["query_id"].n_unique() == 16820
    assert info["train_pairs"] == train.height == 337293  # 10,540 steps of 32
    assert set(pairs["query_id"].unique().to_list()) == set(train["query_id"].unique().to_list())
    with pytest.raises(ValueError, match="carve comparator only"):
        l4.training_pairs("full", n_holdout=0)


@pytest.mark.data
@needs_prepared
def test_training_pairs_counts():
    carve, info = l4.training_pairs("carve")
    assert info["holdout_queries"] == 400 and info["holdout_by_role"] == {"train": 336, "dev": 64}
    assert info["train_queries"] == 16820 - 336
    full, info_full = l4.training_pairs("full")
    assert info_full["train_queries"] == 20888 - 400
    assert info["holdout_sha256"] == info_full["holdout_sha256"]
    assert full.filter(pl.col("query_id").is_in(carve["query_id"].unique().to_list())).equals(carve)
