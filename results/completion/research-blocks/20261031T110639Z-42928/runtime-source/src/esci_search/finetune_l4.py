"""Rung L4: the ESCI README ranking baseline, re-run with the recipe the README used.

Agent-written (2026-10-28). The source is amazon-science/esci-data `ranking/train.py`, launched
by `ranking/launch-experiments-task1.sh` (both last changed 2022-08-05, pinned to
sentence-transformers 2.1.0). It fine-tunes cross-encoder/ms-marco-MiniLM-L-12-v2 as a one-logit
regressor on ESCI gains with MSE, one epoch, and keeps the last-step weights.

The training loop below is sentence-transformers 2.1.0's `CrossEncoder.fit` ported line for line
(6.2 still ships it as `CrossEncoder.old_fit`), plus checkpoints so it can stop and resume under
--max-minutes. 6.2's own `fit` hands the work to the Hugging Face Trainer, which needs `datasets`
and `accelerate` (neither is installed here). sentence-transformers 6.2 still loads the model.

Every deviation from the source is in DEVIATIONS and explained in docs/study/l4.md.

Nothing finished is reused blindly: train() reuses a finished model only when its stored
fingerprint equals the requested one, and score() keeps an existing run file only when its
sidecar names the current checkpoint. Both refuse with MismatchError otherwise.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np

from esci_search import config

README_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-12-v2"  # the id train.py names
MODEL_ID = "cross-encoder/ms-marco-MiniLM-L12-v2"  # the Hub redirects the old id here
MODEL_REVISION = "7b0235231ca2674cb8ca8f022859a6eba2b1c968"  # cached snapshot, checked 2026-10-28
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}  # train.py's esci_label2gain

RECIPE = {
    "source": (
        "amazon-science/esci-data ranking/train.py + launch-experiments-task1.sh (2022-08-05)"
    ),
    "model": README_MODEL_ID,
    "num_labels": 1,
    "activation": "identity",
    "loss": "torch.nn.MSELoss (mean) on gains E 1.0 / S 0.1 / C 0.01 / I 0.0",
    "inputs": "(query.strip(), product_title.strip()), raw title",
    "max_length": 512,
    "truncation": "longest_first",
    "epochs": 1,
    "batch_size": 32,
    "shuffle": True,
    "drop_last": True,
    "lr": 7e-6,
    "warmup_steps": 5000,
    "schedule": "WarmupLinear = transformers.get_linear_schedule_with_warmup",
    "optimizer": "transformers 4.x AdamW (sentence-transformers 2.1.0 CrossEncoder.fit default)",
    "betas": [0.9, 0.999],
    "eps": 1e-6,
    "weight_decay": 0.01,
    "no_decay": ["bias", "LayerNorm.bias", "LayerNorm.weight"],
    "max_grad_norm": 1.0,
    "amp": False,
    "holdout_queries": 400,  # launch script: N_DEV_QUERIES_LOCALE=(400 200 200), us first
    "holdout_random_state": 42,
    "kept_weights": "last step (train.py saves the in-memory model, not the *_tmp best checkpoint)",
}

_HOLDOUT_NOTE = (
    "Holdout: 400 queries, the value the README's launch script passes for us (train.py's "
    "default is 200), drawn by an exact numpy port of sklearn "
    "train_test_split(test_size=400/20888, random_state=42) over ascending query_id, which is "
    "the examples file's first-appearance order. Its only use in train.py was an evaluator that"
    " picked a *_tmp checkpoint the README never loaded, so we just drop the queries."
)
_CARVE_NOTE = (
    "Carve variant: the same 400-query set is removed from the role=train pool (336 of its "
    "16,820 queries, 2.0%), so the carve training set is the full anchor's minus the dev-role "
    "queries. The family-1 comparator therefore trains on 2.0% fewer role=train queries than L7, "
    "a handicap that leans toward the non-inferiority claim; --n-holdout 0 removes it."
)

DEVIATIONS = [
    (
        "Model id: cross-encoder/ms-marco-MiniLM-L-12-v2 now redirects to "
        "cross-encoder/ms-marco-MiniLM-L12-v2 (same repo). Pinned at revision 7b02352; its "
        "pytorch_model.bin LFS sha256 (207bb14d...) is the file the repo held from 2021-08-05 on, "
        "and we load its model.safetensors conversion (2024-12-12, PR #6)."
    ),
    (
        "Training loop: sentence-transformers 2.1.0 CrossEncoder.fit ported line for line (6.2 "
        "ships it as CrossEncoder.old_fit) plus checkpoints, because 6.2's fit runs on the HF "
        "Trainer (needs datasets and accelerate, not installed) and old_fit cannot stop and resume."
    ),
    (
        "Optimizer: transformers.AdamW (removed in transformers 5) is reproduced with "
        "torch.optim.AdamW and a per-step eps of 1e-6/sqrt(1-0.999^t). Same update; the decoupled "
        "decay is applied before rather than after the Adam step, a difference of lr*wd*update "
        "(about 5e-13 per step at lr 7e-6)."
    ),
    _HOLDOUT_NOTE,
    _CARVE_NOTE,
    (
        "Seeds 1/2/3 seed dropout and the shuffle; train.py left both unseeded. The holdout keeps "
        "random_state 42."
    ),
    ("Pairs are sorted by (query_id, product_id) before the seeded shuffle instead of file order."),
    (
        "Attention runs through PyTorch SDPA (transformers 5 default) instead of transformers "
        "4.16's eager path."
    ),
    (
        "Scoring mirrors inference.py (fp32 logits, batch 256, truncation 512) but batches pairs "
        "sorted by length."
    ),
]

VARIANTS = {"carve": ("train",), "full": ("train", "dev")}
RUNG = {"carve": "L4", "full": "L4-anchor"}
SCORE_SPLITS = {"carve": ("dev", "test"), "full": ("test",)}
SMOKE = {"subset_queries": 1000, "max_steps": 300}
CODE_FILES = ("finetune_l4.py", "commands/l4.py")  # under src/esci_search/


class MismatchError(RuntimeError):
    """A finished model, checkpoint or run file does not match what was asked for."""


def deviations(n_holdout: int = 400) -> list[str]:
    """DEVIATIONS as they apply to one run: the holdout notes follow the holdout actually used."""
    if n_holdout == RECIPE["holdout_queries"]:
        return list(DEVIATIONS)
    if n_holdout:
        holdout = (
            f"Holdout: {n_holdout} queries instead of the 400 the README's launch script passes "
            "for us (train.py's default is 200), drawn by the same exact port of sklearn "
            f"train_test_split(test_size={n_holdout}/20888, random_state=42) over ascending "
            "query_id. The queries are dropped, as in the 400 run."
        )
        carve = (
            f"Carve variant: the same {n_holdout}-query set is removed from the role=train pool, "
            "so the carve training set is the full anchor's minus the dev-role queries."
        )
    else:
        holdout = (
            "Holdout: none. train.py held out 400 queries (launch script) only for an evaluator "
            "that picked a *_tmp checkpoint the README never loaded, so this run keeps them."
        )
        carve = (
            "Carve variant: all 16,820 role=train queries, the pool L7 trains on. Not nested in "
            "the full anchor, which drops 336 of them as the README holdout."
        )
    return [holdout if d is _HOLDOUT_NOTE else carve if d is _CARVE_NOTE else d for d in DEVIATIONS]


def system_name(variant: str, seed: int) -> str:
    return f"L4-readme-s{seed}" if variant == "carve" else f"L4-readme-full-s{seed}"


def model_dir(variant: str, seed: int, smoke: bool = False, tag: str = "") -> Path:
    name = f"{variant}-s{seed}"
    if smoke:
        name = f"smoke-{name}" + (f"-{tag}" if tag else "")
    return config.models_dir() / "L4" / name


# ------------------------------------------------------------------------------ data assembly


def readme_query_order(query_ids) -> np.ndarray:
    """The order train.py's `df[query_id].unique()` saw, ascending query_id.

    pandas unique() keeps first-appearance order. In the official examples file the US Task-1
    train rows are non-decreasing in query_id, so sorting reproduces that order without the file.
    The data tests check it on the raw examples file (non-label columns only), never on the
    prepared table: data.prepare builds that with a polars join that does not promise row order.
    """
    return np.unique(np.asarray(query_ids, dtype=np.int64))


def readme_holdout(query_ids_in_order, n_holdout: int = 400, random_state: int = 42) -> np.ndarray:
    """The queries train.py held out: train_test_split(ids, test_size=n/len(ids), random_state)[1].

    sklearn turns a float test_size into ceil(test_size * n) test items (_validate_shuffle_split)
    and takes them from the front of RandomState(random_state).permutation(n)
    (ShuffleSplit._iter_indices). The legacy RandomState stream is frozen, so this is exact.
    """
    ids = np.asarray(query_ids_in_order)
    n = len(ids)
    if not 0 < n_holdout < n:
        raise ValueError(f"need 0 < n_holdout < {n}, got {n_holdout}")
    test_size = n_holdout / n  # train.py: dev_size = args.n_dev_queries / len(list_query_id)
    n_test = math.ceil(test_size * n)
    permutation = np.random.RandomState(random_state).permutation(n)
    return ids[permutation[:n_test]]


def select_holdout(query_ids_in_order, n_holdout: int, variant: str) -> np.ndarray:
    """readme_holdout(), or no holdout at all for `--n-holdout 0` (carve only).

    The full anchor reproduces the README run, which held queries out, so it refuses 0.
    """
    if n_holdout == 0:
        if variant != "carve":
            raise ValueError(
                "--n-holdout 0 is for the carve comparator only; the full anchor keeps the "
                "README's holdout (400)"
            )
        return np.asarray([], dtype=np.int64)
    return readme_holdout(query_ids_in_order, n_holdout)


def assemble_pairs(judgments, titles, *, roles, holdout):
    """Training pairs (query_id, product_id, query, title, gain) for the given roles.

    judgments: query_id, query, product_id, esci_label, role. titles: product_id, product_title.
    Queries in `holdout` are dropped. Text is str.strip()-ed exactly as the 2.1.0 collate did.
    """
    import polars as pl

    frame = judgments.filter(
        pl.col("role").is_in(list(roles)) & ~pl.col("query_id").is_in([int(q) for q in holdout])
    ).join(titles.select("product_id", "product_title"), on="product_id", how="left")
    missing = frame["product_title"].null_count()
    if missing:
        raise ValueError(
            f"{missing} training pairs have no product title (train.py would crash on them)"
        )
    return frame.select(
        "query_id",
        "product_id",
        pl.col("query").map_elements(str.strip, return_dtype=pl.String).alias("query"),
        pl.col("product_title").map_elements(str.strip, return_dtype=pl.String).alias("title"),
        pl.col("esci_label").replace_strict(GAINS, return_dtype=pl.Float64).alias("gain"),
    ).sort("query_id", "product_id")


def load_judgments():
    """Every US Task-1 train judgment with its role (train or dev): train.py's training pool."""
    import polars as pl

    from esci_search import runs

    parts = []
    for split in ("train", "dev"):
        cand = runs.candidates(split).select("query_id", "query", "product_id")
        joined = cand.join(runs.labels(split), on=["query_id", "product_id"], how="inner")
        if joined.height != cand.height:
            raise ValueError(f"{split}: {cand.height - joined.height} candidates without a label")
        parts.append(joined.with_columns(pl.lit(split).alias("role")))
    return pl.concat(parts)


def load_titles(product_ids):
    import polars as pl

    keys = pl.DataFrame({"product_id": pl.Series(product_ids, dtype=pl.String)}).unique()
    return (
        pl.scan_parquet(config.prepared_dir() / "us_products.parquet")
        .select("product_id", "product_title")
        .join(keys.lazy(), on="product_id", how="semi")
        .collect()
    )


def training_pairs(variant: str, n_holdout: int = 400, subset_queries: int | None = None):
    """(pairs, info) for one variant. The holdout is always drawn from all 20,888 queries.

    n_holdout 0 (carve only) keeps every role=train query: the pool L7 trains on.
    """
    import polars as pl

    judgments = load_judgments()
    order = readme_query_order(judgments["query_id"].to_numpy())
    holdout = select_holdout(order, n_holdout, variant)
    roles = judgments.select("query_id", "role").unique()
    held = roles.filter(pl.col("query_id").is_in(holdout.tolist()))
    titles = load_titles(judgments["product_id"].unique())
    pairs = assemble_pairs(judgments, titles, roles=VARIANTS[variant], holdout=holdout)
    if subset_queries:
        keep = np.unique(pairs["query_id"].to_numpy())[:subset_queries]
        pairs = pairs.filter(pl.col("query_id").is_in(keep.tolist()))
    info = {
        "variant": variant,
        "roles": list(VARIANTS[variant]),
        "pool_queries": len(order),
        "holdout_queries": len(holdout),
        "holdout_by_role": {
            r: int(n) for r, n in held.group_by("role").len().sort("role").iter_rows()
        },
        "holdout_sha256": hashlib.sha256(
            ",".join(map(str, sorted(holdout.tolist()))).encode()
        ).hexdigest(),
        "subset_queries": subset_queries,
        "train_queries": int(pairs["query_id"].n_unique()),
        "train_pairs": int(pairs.height),
        "gain_mix": {k: int(v) for k, v in pairs.group_by("gain").len().sort("gain").iter_rows()},
    }
    return pairs, info


def pairs_digest(pairs) -> str:
    """sha256 of the (query_id, product_id, gain) rows, to refuse resuming on different data."""
    return hashlib.sha256(
        pairs.select("query_id", "product_id", "gain").write_csv().encode()
    ).hexdigest()


def run_fingerprint(*, seed: int, info: dict, pairs, stop_at: int, tf32: bool) -> str:
    """sha256 of what decides the trained weights: recipe, seed, data, stop step, precision, base.

    Resuming a checkpoint and reusing a finished model both require an exact match. Keep these
    keys as they are: the finished models store this value. Code hashes go beside it
    (code_sha256), not into it, so a comment edit does not orphan a checkpoint.
    """
    payload = {
        "recipe": RECIPE,
        "seed": seed,
        "info": info,
        "pairs": pairs_digest(pairs),
        "stop_at": stop_at,
        "tf32": tf32,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def code_sha256() -> dict[str, str]:
    """sha256 of the files that train and score L4, recorded in summaries and sidecars."""
    package = Path(__file__).resolve().parent
    return {f"src/esci_search/{name}": _sha256_file(package / name) for name in CODE_FILES}


# ---------------------------------------------------------------------------------- optimizer


def make_optimizer(model):
    """torch AdamW over 2.1.0's parameter groups: no decay on names containing a no_decay entry.

    On CUDA it uses the fused kernel: the same AdamW arithmetic in one launch, which took the
    fp32 loop from 23 to 33 it/s on the RTX 5070 Ti.
    """
    import torch

    named = list(model.named_parameters())
    no_decay = RECIPE["no_decay"]
    groups = [
        {
            "params": [p for n, p in named if not any(nd in n for nd in no_decay)],
            "weight_decay": RECIPE["weight_decay"],
        },
        {"params": [p for n, p in named if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    fused = all(p.is_cuda for _, p in named) or None
    return torch.optim.AdamW(
        groups, lr=RECIPE["lr"], betas=tuple(RECIPE["betas"]), eps=RECIPE["eps"], fused=fused
    )


def set_legacy_eps(optimizer, step: int, eps: float = RECIPE["eps"]) -> None:
    """Make torch AdamW's next step (number `step`, 1-based) equal transformers 4.x AdamW's.

    transformers adds eps to the uncorrected sqrt(v) and folds the bias corrections into the step
    size; torch adds eps after dividing sqrt(v) by sqrt(1 - beta2^t). The two updates are equal
    when torch uses eps / sqrt(1 - beta2^t), which this sets on every group before the step.
    """
    beta2 = optimizer.param_groups[0]["betas"][1]
    scaled = eps / math.sqrt(1.0 - beta2**step)
    for group in optimizer.param_groups:
        group["eps"] = scaled


# ----------------------------------------------------------------------------------- training


def _versions() -> dict:
    import sentence_transformers
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _quiet_hf() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()


def _lock_wait_minutes(budget) -> float:
    return max(0.5, min(30.0, budget.remaining_s() / 60 - 1.0))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def train(
    variant: str,
    seed: int,
    *,
    max_minutes: float | None = None,
    n_holdout: int = 400,
    smoke: bool = False,
    tag: str = "",
    max_steps: int | None = None,
    subset_queries: int | None = None,
    tf32: bool = False,
    save_every: int = 2000,
    log_every: int = 500,
) -> bool:
    """Train one (variant, seed). Returns True when the epoch is finished (now or earlier).

    A finished directory counts only if its stored fingerprint equals the requested run's
    (holdout, tf32, data, recipe, stop step); otherwise this raises MismatchError instead of
    reporting someone else's model as done.
    """
    from esci_search import gpu, jobs

    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    budget = jobs.Budget(max_minutes)
    session_start = time.monotonic()
    if smoke:
        subset_queries = subset_queries or SMOKE["subset_queries"]
        max_steps = max_steps or SMOKE["max_steps"]
    out = model_dir(variant, seed, smoke, tag)
    pairs, info = training_pairs(variant, n_holdout, subset_queries)
    steps_per_epoch = pairs.height // RECIPE["batch_size"]  # drop_last=True
    stop_at = min(steps_per_epoch, max_steps) if max_steps else steps_per_epoch
    fingerprint = run_fingerprint(seed=seed, info=info, pairs=pairs, stop_at=stop_at, tf32=tf32)
    summary_path = out / "train_summary.json"
    if summary_path.exists():
        stored = json.loads(summary_path.read_text(encoding="utf-8")).get("fingerprint")
        if stored != fingerprint:
            raise MismatchError(
                f"{out} holds a finished run with a different config or data (fingerprint "
                f"{str(stored)[:12]}, requested {fingerprint[:12]}). Move the old directory away "
                "to retrain, then rescore with --force."
            )
        print(f"[l4] {out.name}: already trained with this config ({out / 'final'})", flush=True)
        return True

    code = code_sha256()
    print(
        f"[l4] {out.name}: {info['train_queries']:,} queries, {info['train_pairs']:,} pairs, "
        f"{steps_per_epoch:,} steps/epoch (stopping at {stop_at:,}); "
        f"holdout {info['holdout_by_role']}",
        flush=True,
    )
    lock_t0 = time.monotonic()
    try:
        expected = min(budget.remaining_s() / 60, stop_at / 30 / 60 + 1)  # ~30 it/s in fp32
        with gpu.lock(
            f"L4 train {out.name}",
            wait_minutes=_lock_wait_minutes(budget),
            expected_minutes=expected,
        ):
            lock_wait_s = time.monotonic() - lock_t0
            return _train_locked(
                out,
                pairs,
                info,
                variant=variant,
                seed=seed,
                steps_per_epoch=steps_per_epoch,
                stop_at=stop_at,
                fingerprint=fingerprint,
                code=code,
                n_holdout=n_holdout,
                budget=budget,
                tf32=tf32,
                smoke=smoke,
                save_every=save_every,
                log_every=log_every,
                session_start=session_start,
                lock_wait_s=lock_wait_s,
            )
    except RuntimeError as e:
        if str(e).startswith(("GPU busy", "GPU preflight")):
            print(f"[l4] {e}; retry later", flush=True)
            return False
        raise


def _train_locked(
    out,
    pairs,
    info,
    *,
    variant,
    seed,
    steps_per_epoch,
    stop_at,
    fingerprint,
    code,
    n_holdout,
    budget,
    tf32,
    smoke,
    save_every,
    log_every,
    session_start,
    lock_wait_s,
) -> bool:
    _quiet_hf()
    import torch
    import transformers
    from sentence_transformers import CrossEncoder

    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    device = torch.device("cuda")
    torch.manual_seed(seed)  # dropout; the CUDA RNG is restored from the checkpoint on resume
    model_load = time.monotonic()
    ce = CrossEncoder(
        MODEL_ID,
        revision=MODEL_REVISION,
        num_labels=RECIPE["num_labels"],
        max_length=RECIPE["max_length"],
        activation_fn=torch.nn.Identity(),
        device="cuda",
        local_files_only=True,
    )
    model, tokenizer = ce.model, ce.tokenizer
    optimizer = make_optimizer(model)
    scheduler = transformers.get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=RECIPE["warmup_steps"], num_training_steps=steps_per_epoch
    )

    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pt"
    losses = torch.zeros(steps_per_epoch, device=device)
    grad_norms = torch.zeros(steps_per_epoch, device=device)
    sessions: list[dict] = []
    start = 0
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ckpt["fingerprint"] != fingerprint:
            raise MismatchError(
                f"{ckpt_path} was written with a different config or data; move it away"
            )
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        torch.set_rng_state(ckpt["cpu_rng"])
        torch.cuda.set_rng_state(ckpt["cuda_rng"])
        start = int(ckpt["step"])
        losses[:start] = ckpt["losses"][:start].to(device)
        grad_norms[:start] = ckpt["grad_norms"][:start].to(device)
        sessions = json.loads(ckpt["sessions"])
        print(f"[l4] resumed at step {start:,} of {stop_at:,}", flush=True)
    setup_s = time.monotonic() - session_start - lock_wait_s  # GPU-lock waiting is reported apart
    print(
        f"[l4] model ready in {time.monotonic() - model_load:.1f}s (setup {setup_s:.1f}s, "
        f"GPU lock wait {lock_wait_s:.0f}s)",
        flush=True,
    )

    def session_record(step: int, loop_s: float) -> dict:
        return {
            "start_step": start,
            "end_step": step,
            "lock_wait_s": round(lock_wait_s, 1),
            "setup_s": round(setup_s, 1),
            "loop_s": round(loop_s, 1),
            "it_s": round((step - start) / loop_s, 3) if loop_s > 0 else None,
            "code_sha256": code,
        }

    queries = pairs["query"].to_list()
    titles = pairs["title"].to_list()
    gains = torch.tensor(pairs["gain"].to_numpy(), dtype=torch.float32)
    order = torch.randperm(
        len(queries), generator=torch.Generator().manual_seed(seed)
    )  # shuffle=True
    batch_size = RECIPE["batch_size"]
    loss_fct = torch.nn.MSELoss()

    def save_ckpt(step: int, session: dict) -> None:
        tmp = ckpt_path.with_name(ckpt_path.name + ".part")
        torch.save(
            {
                "fingerprint": fingerprint,
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
                "losses": losses[:step].cpu(),
                "grad_norms": grad_norms[:step].cpu(),
                "sessions": json.dumps(sessions + [session]),
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    model.train()
    model.zero_grad()
    torch.cuda.reset_peak_memory_stats()
    loop_start = time.monotonic()
    step = start
    while step < stop_at:
        idx = order[step * batch_size : (step + 1) * batch_size]
        rows = idx.tolist()
        features = tokenizer(
            [queries[i] for i in rows],
            [titles[i] for i in rows],
            padding=True,
            truncation=RECIPE["truncation"],
            max_length=RECIPE["max_length"],
            return_tensors="pt",
        ).to(device)
        labels = gains[idx].to(device)
        logits = model(**features, return_dict=True).logits.view(-1)  # identity activation
        loss = loss_fct(logits, labels)
        loss.backward()
        grad_norms[step] = torch.nn.utils.clip_grad_norm_(
            model.parameters(), RECIPE["max_grad_norm"]
        )
        set_legacy_eps(optimizer, step + 1)
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        losses[step] = loss.detach()
        step += 1

        if step % log_every == 0 or step == stop_at:
            elapsed = time.monotonic() - loop_start
            recent = losses[max(0, step - log_every) : step].mean().item()
            lr = scheduler.get_last_lr()[0]
            rate = f"{(step - start) / elapsed:.2f}" if elapsed > 0 else "unmeasured"
            print(
                f"[l4] step {step:,}/{stop_at:,} loss {recent:.5f} lr {lr:.3e} "
                f"{rate} it/s",
                flush=True,
            )
        if step < stop_at and (budget.expired() or (save_every and step % save_every == 0)):
            save_ckpt(step, session_record(step, time.monotonic() - loop_start))
            if budget.expired():
                print(f"[l4] time budget reached at step {step:,}; checkpoint saved", flush=True)
                return False

    sessions.append(session_record(step, time.monotonic() - loop_start))
    final = out / "final"
    model.save_pretrained(final)  # what 2.1.0's CrossEncoder.save did: HF model + tokenizer
    tokenizer.save_pretrained(final)
    loss_np = losses.cpu().numpy()[:step].astype(np.float64)
    gnorm_np = grad_norms.cpu().numpy()[:step].astype(np.float64)
    np.save(out / "losses.npy", loss_np)
    np.save(out / "grad_norms.npy", gnorm_np)
    total_loop = sum(s["loop_s"] for s in sessions)
    weights = final / "model.safetensors"
    summary = {
        "system": None if smoke else system_name(variant, seed),
        "rung": None if smoke else RUNG[variant],
        "variant": variant,
        "seed": seed,
        "smoke": smoke,
        "steps": step,
        "steps_per_epoch": steps_per_epoch,
        "data": info,
        "recipe": RECIPE,
        "deviations": deviations(n_holdout),
        "matmul_precision": "tf32" if tf32 else "fp32 (ieee)",
        "model_id": MODEL_ID,
        "readme_model_id": README_MODEL_ID,
        "model_revision": MODEL_REVISION,
        "final_dir": str(final),
        "final_weights_sha256": _sha256_file(weights) if weights.exists() else None,
        "loss": {
            "final_last_1000_steps_mean": float(loss_np[-1000:].mean()),
            "epoch_mean": float(loss_np.mean()),
            "first_500_steps_mean": float(loss_np[:500].mean()),
            "last_step": float(loss_np[-1]),
            "by_1000_steps": [
                round(float(loss_np[i : i + 1000].mean()), 6) for i in range(0, step, 1000)
            ],
        },
        "grad_norm": {
            "median": float(np.median(gnorm_np)),
            "p95": float(np.quantile(gnorm_np, 0.95)),
            "clipped_share": float((gnorm_np > RECIPE["max_grad_norm"]).mean()),
        },
        "it_s": round(step / total_loop, 3) if total_loop else None,
        "loop_seconds": round(total_loop, 1),
        "wall_seconds": round(sum(s["loop_s"] + s["setup_s"] for s in sessions), 1),
        "gpu_lock_wait_seconds": round(sum(s.get("lock_wait_s", 0.0) for s in sessions), 1),
        "sessions": sessions,
        "peak_gpu_mem_mib_last_session": round(torch.cuda.max_memory_allocated() / 2**20),
        "fingerprint": fingerprint,
        "code_sha256": code,  # the finishing session's; each session records its own
        "versions": _versions(),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if ckpt_path.exists():
        ckpt_path.unlink()  # 400 MB of optimizer state; the final weights are what we keep
    print(
        f"[l4] {out.name} finished: {step:,} steps, final loss (last 1,000 steps) "
        f"{summary['loss']['final_last_1000_steps_mean']:.5f}, {summary['it_s']} it/s, "
        f"wall {summary['wall_seconds']:.0f}s",
        flush=True,
    )
    return True


# ------------------------------------------------------------------------------------ scoring


def _run_meta(
    variant: str, seed: int, summary: dict, final: Path, batch_size: int, weights_sha256: str
) -> dict:
    """Sidecar fields for a run file (runs.write_run adds the hashes, counts and times)."""
    pool = "role=train queries" if variant == "carve" else "all US Task-1 train queries (train+dev)"
    held = summary["data"]["holdout_queries"]
    trained_on = (
        f"{pool} minus the README's {held}-query holdout" if held else f"{pool}, no holdout"
    )
    meta = {
        "rung": RUNG[variant],
        "description": (
            "ESCI README ranking recipe (ms-marco-MiniLM-L-12-v2, MSE on 1/0.1/0.01/0, lr 7e-6, "
            f"warmup 5,000, batch 32, 1 epoch) re-run on {trained_on}; raw fp32 logits"
        ),
        "config": {
            "variant": variant,
            "recipe": RECIPE,
            "deviations": deviations(held),
            "data": summary["data"],
            "train_steps": summary["steps"],
            "train_fingerprint": summary.get("fingerprint"),
            "final_train_loss": summary["loss"]["final_last_1000_steps_mean"],
            "matmul_precision_train": summary["matmul_precision"],
            "scoring": (
                f"fp32 logits, no autocast, batch {batch_size} sorted by length, "
                "truncation longest_first at 512"
            ),
        },
        "seed": seed,
        "model_ids": {
            "base": MODEL_ID,
            "base_revision": MODEL_REVISION,
            "readme_id": README_MODEL_ID,
            "checkpoint": str(final),
            "checkpoint_sha256": weights_sha256,
        },
        # Scoring code now; training code as train_summary.json recorded it (None before the
        # 2026-10-28 review fix added the field).
        "code_sha256": {"scoring": code_sha256(), "training": summary.get("code_sha256")},
    }
    if variant == "full":
        meta["declared_exception"] = "anchor:readme-recipe-L4"
    return meta


def score(
    variant: str,
    seed: int,
    splits=None,
    *,
    max_minutes: float | None = None,
    force: bool = False,
    batch_size: int = 256,
) -> bool:
    """Write the Protocol A run files for one trained (variant, seed). True when all exist.

    The weights in final/ must be the ones train_summary.json recorded. An existing run file
    counts as done only if its sidecar's checkpoint_sha256 names those weights; otherwise this
    raises MismatchError, and force=True rescores (then rebuild the run manifest).
    """
    from esci_search import gpu, jobs, runs

    splits = tuple(splits or SCORE_SPLITS[variant])
    bad = [s for s in splits if s not in SCORE_SPLITS[variant]]
    if bad:
        raise ValueError(
            f"variant {variant} scores only {SCORE_SPLITS[variant]}, not {bad} "
            "(the full anchor trained on the dev queries)"
        )
    out = model_dir(variant, seed)
    summary_path = out / "train_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"{out} is not trained yet: run `esci l4 train --variant {variant} --seed {seed}`"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    final = out / "final"
    weights_sha256 = _sha256_file(final / "model.safetensors")
    if weights_sha256 != summary.get("final_weights_sha256"):
        raise MismatchError(
            f"{final / 'model.safetensors'} (sha256 {weights_sha256[:12]}) is not the checkpoint "
            f"{summary_path} recorded ({str(summary.get('final_weights_sha256'))[:12]})"
        )
    system = system_name(variant, seed)
    existing = [s for s in splits if runs.run_exists("A", s, system)]
    stale = [s for s in existing if _scored_checkpoint(s, system) != weights_sha256]
    if stale and not force:
        raise MismatchError(
            f"{system}: the {', '.join(stale)} run file(s) were not scored from the checkpoint "
            f"in {final} (sha256 {weights_sha256[:12]}). Rescore with --force and rebuild the run "
            "manifest, or restore the checkpoint they came from."
        )
    todo = list(splits) if force else [s for s in splits if s not in existing]
    if not todo:
        print(
            f"[l4] {system}: run files for {', '.join(splits)} already exist, scored from this "
            "checkpoint",
            flush=True,
        )
        return True
    budget = jobs.Budget(max_minutes)
    try:
        with gpu.lock(
            f"L4 score {system}",
            wait_minutes=_lock_wait_minutes(budget),
            expected_minutes=1.5 * len(todo),  # dev ~20-30 s, test ~40 s, plus model load
        ):
            _quiet_hf()
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            torch.set_float32_matmul_precision("highest")
            model = AutoModelForSequenceClassification.from_pretrained(final).to("cuda").eval()
            tokenizer = AutoTokenizer.from_pretrained(final)
            for split in todo:
                if budget.expired():
                    return False
                start = time.monotonic()
                frame = score_pairs(model, tokenizer, runs.candidates(split), batch_size=batch_size)
                meta = _run_meta(variant, seed, summary, final, batch_size, weights_sha256)
                meta["score_seconds"] = round(time.monotonic() - start, 1)
                path = runs.write_run(frame, protocol="A", split=split, system=system, meta=meta)
                print(
                    f"[l4] wrote {path} ({frame.height:,} rows, {meta['score_seconds']}s)",
                    flush=True,
                )
                if split == "dev":
                    check = dev_spearman(frame)
                    (out / "dev_check.json").write_text(
                        json.dumps(check, indent=2), encoding="utf-8"
                    )
                    print(
                        f"[l4] dev mean within-query Spearman(score, gain) {check['mean']:.4f} "
                        f"over {check['n_queries']:,} queries ({check['n_undefined']} undefined)",
                        flush=True,
                    )
    except RuntimeError as e:
        if str(e).startswith(("GPU busy", "GPU preflight")):
            print(f"[l4] {e}; retry later", flush=True)
            return False
        raise
    return all(runs.run_exists("A", s, system) for s in splits)


def _scored_checkpoint(split: str, system: str) -> str | None:
    """The checkpoint_sha256 a run file's sidecar records, or None without a readable sidecar."""
    from esci_search import runs

    sidecar = runs.run_path("A", split, system).with_suffix(".json")
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return (meta.get("model_ids") or {}).get("checkpoint_sha256")


def score_pairs(model, tokenizer, candidates, *, batch_size: int = 256):
    """(query_id, product_id, score) with raw fp32 logits for every candidate row."""
    import polars as pl
    import torch

    titles = load_titles(candidates["product_id"].unique())
    frame = candidates.select("query_id", "product_id", "query").join(
        titles, on="product_id", how="left"
    )
    if frame["product_title"].null_count():
        raise ValueError("candidates without a product title")
    queries = [q.strip() for q in frame["query"].to_list()]
    texts = [t.strip() for t in frame["product_title"].to_list()]
    order = np.argsort([-(len(q) + len(t)) for q, t in zip(queries, texts)], kind="stable")
    scores = np.empty(len(queries), dtype=np.float64)
    device = next(model.parameters()).device
    with torch.inference_mode():
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            features = tokenizer(
                [queries[j] for j in idx],
                [texts[j] for j in idx],
                padding=True,
                truncation=True,
                max_length=RECIPE["max_length"],
                return_tensors="pt",
            ).to(device)
            logits = model(**features).logits
            if logits.dtype != torch.float32:
                raise RuntimeError(f"expected fp32 logits, got {logits.dtype}")
            scores[idx] = logits.view(-1).double().cpu().numpy()
    return frame.select("query_id", "product_id").with_columns(pl.Series("score", scores))


def dev_spearman(run) -> dict:
    """Mean within-query Spearman(score, gain) on dev, a sanity check that needs no evaluator.

    Average ranks for ties; queries where either side is constant have no Spearman and are
    counted, not averaged.
    """
    import polars as pl

    from esci_search import runs

    joined = run.join(runs.labels("dev"), on=["query_id", "product_id"], how="inner").with_columns(
        pl.col("esci_label").replace_strict(GAINS, return_dtype=pl.Float64).alias("gain")
    )
    per_query = (
        joined.with_columns(
            pl.col("score").rank("average").over("query_id").alias("rank_score"),
            pl.col("gain").rank("average").over("query_id").alias("rank_gain"),
        )
        .group_by("query_id")
        .agg(pl.corr("rank_score", "rank_gain").alias("rho"))
    )
    valid = per_query.filter(pl.col("rho").is_not_null() & pl.col("rho").is_not_nan())
    return {
        "split": "dev",
        "gain_table": "linear_corrected (E 1, S 0.1, C 0.01, I 0)",
        "mean": float(valid["rho"].mean()),
        "n_queries": valid.height,
        "n_undefined": per_query.height - valid.height,
        "n_rows": joined.height,
    }
