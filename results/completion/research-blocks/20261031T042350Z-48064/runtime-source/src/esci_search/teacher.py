"""Rung L6, the teacher: gte-reranker-modernbert-base fine-tuned as a 4-class E/S/C/I classifier.

Agent-written (2026-10-28). Plan section 2.3: Alibaba-NLP/gte-reranker-modernbert-base gets a
fresh four-way head, is trained with cross-entropy on the ESCI labels, and ranks candidates by the
expected gain P(E) + 0.1 P(S) + 0.01 P(C). It reads bullets (template "tbcb") because it is not
latency-bound; the served student (L7) learns from its scores. docs/study/teacher.md explains
every choice and deviation.

Three models share one recipe:
- "full" trains on every role=train query and writes the dev and test run files L6-teacher.
- "f0" and "f1" train on the role=train queries with runs.fold_of(query_norm) == 0 or 1. Each
  scores the other fold's train candidates, and the two halves make the train run file
  L6-teacher-xfit, so every train query is scored by a model that never trained on it: the LTR
  features and the distillation pseudo-labels need that, and leakage.assert_cross_fitted proves
  it when the halves are assembled. (leakage.py names a fold model by the fold it scores; here fk
  is the model trained on fold k. Same pairing, other label.) Their dev run files are a check
  that the half-data models are close to the full one.

Precision. Training runs bf16 autocast over fp32 master weights. Scoring runs the fp32 weights
without autocast, so the logits are fp32 (TF32 matmuls only on request, recorded in the sidecar).
The expected gain is computed from those fp32 logits in float64: an fp32 softmax rounds P(E) to
exactly 1.0 once the E logit leads the rest by about 17, and two confident Exacts would then tie.
The four logits of every scored row are kept under ESCI_DATA/artifacts/teacher/<variant>/.

Patterns shared with zeroshot.py and finetune_l4.py:
- one forward pass per distinct model input (the token-id sequence after truncation), so
  token-identical inputs tie exactly; scoring batches are sorted by length and their logits cached
  in resumable shards;
- a fingerprint of everything that decides the weights, with code_sha256 beside it, so a
  checkpoint or a finished model is reused only for the run that made it (MismatchError);
- a custom training loop (datasets and accelerate are not installed) whose checkpoints hold the
  model, optimizer, scheduler, RNG state and data position, under --max-minutes (PARTIAL/DONE);
- GpuUnavailable when gpu.lock refuses because another session holds the GPU (exit code 3).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from esci_search import config

if TYPE_CHECKING:
    import polars as pl

MODEL_ID = "Alibaba-NLP/gte-reranker-modernbert-base"
MODEL_REVISION = (
    "f7481e6055501a30fb19d090657df9ec1f79ab2c"  # the cached snapshot, checked 2026-10-28
)
BASE_WEIGHTS_SHA256 = "13c533d902d6a48fa97375c6856c3e60854f9228ea760e3fc18ebde057e0cf31"  # LFS

CLASSES = ("E", "S", "C", "I")  # class id = position, the order of evaluator.LABELS
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}  # linear_corrected: the score's weights
TEMPLATE = "tbcb"  # title, brand, color, bullets (text.TEMPLATES)

# max_len was chosen from MAX_LEN_CHOICES with the teacher's own tokenizer: the longest that keeps
# one full-train epoch under about 25 GPU-minutes (docs/study/teacher.md has the measurements).
MAX_LEN_CHOICES = (192, 256, 320)
MAX_LEN = 320
SAMPLERS = ("grouped", "random")
SAMPLER = "grouped"
MEGABATCH = 50  # batches per length-sorted megabatch (the grouped sampler)

SEED = 1
BATCH_SIZE = 32
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.06
MAX_GRAD_NORM = 1.0
BETAS = (0.9, 0.999)
EPS = 1e-8

VARIANTS = ("full", "f0", "f1")
SCORE_SPLITS = {"full": ("dev", "test"), "f0": ("train", "dev"), "f1": ("train", "dev")}
RUNG = {"full": "L6", "f0": "L6-fold", "f1": "L6-fold"}
XFIT_RUNG = "L6-xfit"
SMOKE = {"subset_queries": 1000, "max_steps": 300}
CODE_FILES = ("teacher.py", "commands/teacher.py")  # under src/esci_search/

SHARD_SIZE = (
    8192  # distinct inputs per cached logits shard; the time budget is checked between them
)
BATCH_TOKENS = 65536  # padded tokens per scoring batch (fp32, no gradients)
MAX_SCORE_BATCH = 512
EST_TRAIN_IT_S = 7.0  # for the GPU lock's expected end only
EST_SCORE_PAIRS_S = 400.0

TEST_EXPOSURE = (
    "not checked: the base reranker (Alibaba-NLP, released 2025-01, after ESCI's 2022 release) "
    "does not list its training data in full, so label it possibly test-contaminated in any test "
    "claim"
)

DEVIATIONS = [
    (
        "Score arithmetic: P(E) + 0.1 P(S) + 0.01 P(C) is computed from the fp32 logits in float64, "
        "not fp32. An fp32 softmax returns exactly 1.0 for P(E) once the E logit leads the others "
        "by about 17, so confident Exacts would tie; float64 moves that point past 36. The fp32 "
        "version's tie counts are in each sidecar's stats."
    ),
    (
        "Sampler: batches are length-grouped (Hugging Face group_by_length's scheme: shuffle, cut "
        f"into megabatches of {MEGABATCH} batches, sort each megabatch by length) so a batch pads "
        "to its own longest pair, not to max_len. Every pair is still seen once per epoch in a "
        "seeded random megabatch order; this is what let max_len reach 320 within the budget."
    ),
]


class MismatchError(RuntimeError):
    """A finished model, checkpoint or output file does not match what was asked for."""


class GpuUnavailable(RuntimeError):
    """gpu.lock refused: another session holds the GPU (ledger) or its memory is in use."""


def recipe(max_len: int = MAX_LEN, sampler: str = SAMPLER, epochs: int = 1) -> dict:
    """Everything that defines the training run besides the data and the stop step."""
    sampler_text = (
        f"length-grouped: seeded permutation, megabatches of {MEGABATCH} x {BATCH_SIZE} pairs "
        "each sorted by token length (longest first), cut into batches"
        if sampler == "grouped"
        else "seeded permutation cut into batches"
    )
    return {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "base_weights_sha256": BASE_WEIGHTS_SHA256,
        "head": (
            "AutoModelForSequenceClassification, num_labels 4, ignore_mismatched_sizes: the "
            "768->1 classifier is replaced by a fresh 768->4 linear (truncated normal, std "
            "768^-0.5, zero bias); the mean pooling and the dense+GELU+LayerNorm head keep the "
            "reranker's weights"
        ),
        "classes": list(CLASSES),
        "loss": "cross-entropy over E/S/C/I, mean over the batch, computed in fp32",
        "score": "P(E) + 0.1 P(S) + 0.01 P(C) from the fp32 logits, in float64",
        "query": "the raw query string (runs.candidates 'query'), unmodified",
        "doc": f"text.doc_texts(text.product_frame(), {TEMPLATE!r})",
        "max_length": max_len,
        "truncation": "longest_first (the pair's longer side loses tokens first)",
        "attention": "sdpa (no flash-attn on Windows); right padding with an attention mask",
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "last_batch": "kept: every pair is seen once per epoch",
        "sampler": sampler_text,
        "optimizer": "torch.optim.AdamW (fused on CUDA)",
        "lr": LR,
        "betas": list(BETAS),
        "eps": EPS,
        "weight_decay": WEIGHT_DECAY,
        "no_decay": "1-D parameters: the LayerNorm weights and the classifier bias",
        "schedule": (
            "linear warmup over ceil(6% of the steps) to lr, then linear decay to 0 "
            "(transformers.get_linear_schedule_with_warmup)"
        ),
        "warmup_ratio": WARMUP_RATIO,
        "max_grad_norm": MAX_GRAD_NORM,
        "amp": "bf16 autocast over fp32 master weights; no loss scaling",
        "matmul_precision": "highest (autocast matmuls run in bf16 regardless)",
        "dropout": "none: every dropout rate in the model config is 0",
        "seed": SEED,
        "seed_controls": "the head init (torch.manual_seed before loading) and the batch order",
    }


# ------------------------------------------------------------------------------- names, paths


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {', '.join(VARIANTS)}")


def _suffix(epochs: int) -> str:
    return "" if epochs == 1 else f"-e{epochs}"


def system_name(variant: str, epochs: int = 1) -> str:
    _check_variant(variant)
    base = "L6-teacher" if variant == "full" else f"L6-teacher-{variant}"
    return base + _suffix(epochs)


def xfit_system(epochs: int = 1) -> str:
    return "L6-teacher-xfit" + _suffix(epochs)


def model_dir(variant: str, epochs: int = 1, smoke: bool = False, tag: str = "") -> Path:
    _check_variant(variant)
    name = variant + _suffix(epochs)
    if smoke:
        name = f"smoke-{name}" + (f"-{tag}" if tag else "")
    return config.models_dir() / "L6" / name


def artifact_dir(variant: str, epochs: int = 1) -> Path:
    _check_variant(variant)
    return config.artifacts_dir() / "teacher" / (variant + _suffix(epochs))


def logits_path(variant: str, split: str, epochs: int = 1) -> Path:
    """ESCI_DATA/artifacts/teacher/<variant>/<split>_logits.parquet, with a .json sidecar."""
    return artifact_dir(variant, epochs) / f"{split}_logits.parquet"


def token_cache_dir() -> Path:
    return config.artifacts_dir() / "teacher" / "tokens"


# ------------------------------------------------------------------- labels, scores, folds


def class_index(labels: Sequence[str]) -> np.ndarray:
    """ESCI labels as class ids, E 0 / S 1 / C 2 / I 3 (CLASSES order). Anything else raises."""
    index = {c: i for i, c in enumerate(CLASSES)}
    values = list(labels)
    out = np.empty(len(values), dtype=np.int64)
    for i, label in enumerate(values):
        if label not in index:
            raise ValueError(f"row {i}: {label!r} is not an ESCI label ({', '.join(CLASSES)})")
        out[i] = index[label]
    return out


def class_gains(dtype=np.float64) -> np.ndarray:
    """GAINS as a vector in CLASSES order."""
    return np.array([GAINS[c] for c in CLASSES], dtype=dtype)


def expected_gain(logits, dtype=np.float64) -> np.ndarray:
    """P(E) + 0.1 P(S) + 0.01 P(C) per row of (n, 4) logits in CLASSES order.

    The softmax is computed stably (max subtracted) in `dtype`. float64 is the scoring default;
    dtype=np.float32 exists only to count the ties an fp32 computation would have made.
    """
    x = np.asarray(logits)
    if x.ndim != 2 or x.shape[1] != len(CLASSES):
        raise ValueError(f"expected (n, {len(CLASSES)}) logits, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("logits contain NaN or infinity")
    x = x.astype(dtype)
    x = x - x.max(axis=1, keepdims=True)
    p = np.exp(x)
    p /= p.sum(axis=1, keepdims=True)
    return (p * class_gains(dtype)).sum(axis=1)


def top2_margin(logits) -> np.ndarray:
    """How far each row's largest logit leads the runner-up: what makes a softmax saturate."""
    s = np.sort(np.asarray(logits, dtype=np.float64), axis=1)
    return s[:, -1] - s[:, -2]


def fold_trained(variant: str) -> int | None:
    """The train fold a variant trains on: None for full (both folds), k for fk."""
    _check_variant(variant)
    return None if variant == "full" else int(variant[1])


def fold_scored(variant: str) -> int:
    """The train fold a fold model scores for the cross-fitted run: the one it did not train on."""
    k = fold_trained(variant)
    if k is None:
        raise ValueError("the full model trained on both folds; it scores no train query")
    return 1 - k


def scorer_of_fold(fold: int) -> str:
    """The fold model that scores the train queries of `fold`: the one trained on the other fold."""
    if fold not in (0, 1):
        raise ValueError(f"fold must be 0 or 1, got {fold!r}")
    return f"f{1 - fold}"


def training_rows(frame: pl.DataFrame, variant: str) -> pl.DataFrame:
    """The train rows a variant trains on: all of them (full) or those of fold k (fk)."""
    import polars as pl

    k = fold_trained(variant)
    return frame if k is None else frame.filter(pl.col("fold") == k)


def xfit_rows(frame: pl.DataFrame, variant: str) -> pl.DataFrame:
    """The train rows a fold model scores for L6-teacher-xfit: the other fold's."""
    import polars as pl

    return frame.filter(pl.col("fold") == fold_scored(variant))


def queries_sha256(query_norms) -> str:
    """sha256 of the sorted distinct normalized queries: names a training query set."""
    distinct = sorted(set(query_norms))
    return hashlib.sha256("\n".join(distinct).encode()).hexdigest()


# ------------------------------------------------------------------------------------- data


def split_pairs(split: str) -> pl.DataFrame:
    """Every judged candidate of a split with its model text, sorted by (query_id, product_id).

    Columns: row (0..n-1, this order), query_id, product_id, query (raw), query_norm, fold
    (runs.fold_of(query_norm)), doc (text.doc_texts(product_frame(), "tbcb")) and, for train and
    dev, label (class id). Test has no labels here, ever.
    """
    import polars as pl

    from esci_search import runs, text

    frame = runs.candidates(split).select("query_id", "product_id", "query", "query_norm")
    if split != "test":
        joined = frame.join(runs.labels(split), on=["query_id", "product_id"], how="inner")
        if joined.height != frame.height:
            raise ValueError(f"{split}: {frame.height - joined.height} candidates without a label")
        labels = class_index(joined["esci_label"].to_list())
        frame = joined.drop("esci_label").with_columns(pl.Series("label", labels, dtype=pl.Int64))
    products = text.product_frame(columns=text.TEMPLATES[TEMPLATE]).join(
        frame.select("product_id").unique(), on="product_id", how="semi"
    )
    docs = products.select("product_id", text.doc_text_expr(TEMPLATE).alias("doc"))
    frame = frame.join(docs, on="product_id", how="left")
    missing = frame["doc"].null_count()
    if missing:
        raise ValueError(f"{split}: {missing} candidates are not in the cleaned catalog")
    folds = {q: runs.fold_of(q) for q in frame["query_norm"].unique().to_list()}
    frame = frame.with_columns(
        pl.col("query_norm").replace_strict(folds, return_dtype=pl.Int64).alias("fold")
    )
    return frame.sort("query_id", "product_id").with_row_index("row")


def pairs_sha256(frame: pl.DataFrame) -> str:
    """sha256 of the (query_id, product_id[, label]) rows, in order."""
    cols = [c for c in ("query_id", "product_id", "label") if c in frame.columns]
    return hashlib.sha256(frame.select(cols).write_csv().encode()).hexdigest()


def texts_sha256(queries: Sequence[str], docs: Sequence[str]) -> str:
    """sha256 of the (query, doc) strings, in order."""
    h = hashlib.sha256()
    for q, d in zip(queries, docs, strict=True):
        h.update(q.encode())
        h.update(b"\x00")
        h.update(d.encode())
        h.update(b"\x01")
    return h.hexdigest()


# --------------------------------------------------------------------------------- tokens


class Encoded:
    """Token ids of n pairs, concatenated: row i is ids[offsets[i]:offsets[i + 1]].

    full_len holds each pair's length before truncation, so full_len > max_len marks the pairs
    that lost tokens. ids are uint16 (the vocabulary has 50,368 entries).
    """

    def __init__(self, ids: np.ndarray, offsets: np.ndarray, full_len: np.ndarray):
        self.ids = np.asarray(ids)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.full_len = np.asarray(full_len, dtype=np.int32)
        if self.offsets.ndim != 1 or self.offsets[0] != 0 or self.offsets[-1] != len(self.ids):
            raise ValueError("offsets must run from 0 to len(ids)")
        if len(self.full_len) != len(self.offsets) - 1:
            raise ValueError("one full length per row")
        self.lengths = np.diff(self.offsets)
        if len(self.lengths) and self.lengths.min() <= 0:
            raise ValueError("every row needs at least one token")

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def row(self, i: int) -> np.ndarray:
        return self.ids[self.offsets[i] : self.offsets[i + 1]]

    def key(self, i: int) -> bytes:
        """The model input of row i as bytes: equal keys are the same input."""
        return self.row(i).tobytes()


def encode_pairs(
    tokenizer, queries: Sequence[str], docs: Sequence[str], max_len: int, *, chunk: int = 8192
) -> Encoded:
    """Tokenize (query, doc) pairs as the model sees them: [CLS] q [SEP] d [SEP], longest_first
    truncation at max_len, no padding.

    Each chunk is tokenized once without truncation (which gives the full lengths), and only the
    pairs longer than max_len are tokenized again with truncation. For the others truncation is a
    no-op, so every row equals tokenizer(q, d, truncation="longest_first", max_length=max_len).
    """
    if len(queries) != len(docs):
        raise ValueError(f"{len(queries)} queries but {len(docs)} docs")
    n = len(queries)
    lengths = np.zeros(n, dtype=np.int64)
    full = np.zeros(n, dtype=np.int32)
    parts = []
    for s in range(0, n, chunk):
        q, d = list(queries[s : s + chunk]), list(docs[s : s + chunk])
        ids = tokenizer(q, d, truncation=False, return_attention_mask=False)["input_ids"]
        full[s : s + len(ids)] = [len(x) for x in ids]
        long = [i for i, x in enumerate(ids) if len(x) > max_len]
        if long:
            cut = tokenizer(
                [q[i] for i in long],
                [d[i] for i in long],
                truncation="longest_first",
                max_length=max_len,
                return_attention_mask=False,
            )["input_ids"]
            for i, x in zip(long, cut, strict=True):
                ids[i] = x
        sizes = [len(x) for x in ids]
        lengths[s : s + len(ids)] = sizes
        parts.append(
            np.fromiter(itertools.chain.from_iterable(ids), dtype=np.int64, count=sum(sizes))
        )
    flat = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    if flat.size and (flat.min() < 0 or flat.max() > np.iinfo(np.uint16).max):
        raise ValueError("token ids do not fit in uint16")
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    return Encoded(flat.astype(np.uint16), offsets, full)


def tokenizer_fingerprint(tokenizer) -> str:
    """sha256 of what decides the token ids: the backend (vocab, merges, normalizer, templates)
    without its mutable truncation/padding state, the truncation side and the special tokens."""
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    backend.pop("truncation", None)
    backend.pop("padding", None)
    payload = {
        "class": type(tokenizer).__name__,
        "backend": backend,
        "truncation_side": tokenizer.truncation_side,
        "special": [tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def encoded_split(
    split: str, frame: pl.DataFrame, tokenizer, max_len: int, *, log: Callable[[str], None] = print
) -> Encoded:
    """encode_pairs over a split_pairs() frame, cached under ESCI_DATA/artifacts/teacher/tokens.

    The cache file is keyed by the tokenizer fingerprint, max_len and a digest of every (query,
    doc) string in row order, so a changed catalog, template or tokenizer re-encodes.
    """
    queries, docs = frame["query"].to_list(), frame["doc"].to_list()
    key = hashlib.sha256(
        json.dumps(
            {
                "tokenizer": tokenizer_fingerprint(tokenizer),
                "max_len": max_len,
                "truncation": "longest_first",
                "texts": texts_sha256(queries, docs),
                "rows": len(queries),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    path = token_cache_dir() / f"{split}-L{max_len}-{key[:16]}.npz"
    if path.exists():
        with np.load(path) as z:
            enc = Encoded(z["ids"], z["offsets"], z["full_len"])
        if len(enc) == len(queries):
            return enc
    start = time.monotonic()
    enc = encode_pairs(tokenizer, queries, docs, max_len)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:  # np.savez(path) would append ".npz" to the .part name
        np.savez(f, ids=enc.ids, offsets=enc.offsets, full_len=enc.full_len)
    tmp.replace(path)
    log(
        f"[teacher] tokenized {split} ({len(enc):,} pairs, max_len {max_len}) in "
        f"{time.monotonic() - start:.0f}s; cached at {path.name}"
    )
    return enc


def truncation_stats(enc: Encoded, rows: np.ndarray, max_len: int) -> dict:
    """Truncated share and token counts over the given rows."""
    full = enc.full_len[rows].astype(np.int64)
    kept = enc.lengths[rows]
    return {
        "max_len": max_len,
        "truncated_share": float((full > max_len).mean()) if len(rows) else 0.0,
        "mean_tokens": float(kept.mean()) if len(rows) else 0.0,
        "mean_tokens_untruncated": float(full.mean()) if len(rows) else 0.0,
        "tokens_kept_share": float(kept.sum() / full.sum()) if len(rows) else 1.0,
    }


# ----------------------------------------------------------------------------------- batches


def batch_order(
    lengths: np.ndarray,
    batch_size: int,
    seed: int,
    epochs: int = 1,
    sampler: str = SAMPLER,
    megabatch: int = MEGABATCH,
) -> list[np.ndarray]:
    """Batches of positions into `lengths`: every position once per epoch.

    Each epoch draws a fresh permutation from one seeded numpy Generator. "random" cuts it into
    batches. "grouped" first cuts it into megabatches of megabatch * batch_size, sorts each by
    length (longest first, stable), then cuts batches, so a batch pads to similar lengths while
    its megabatch is still a random draw. The last batch of an epoch may be short.
    """
    if sampler not in SAMPLERS:
        raise ValueError(f"unknown sampler {sampler!r}")
    lengths = np.asarray(lengths)
    rng = np.random.default_rng(seed)
    batches: list[np.ndarray] = []
    for _ in range(epochs):
        perm = rng.permutation(len(lengths))
        if sampler == "random":
            batches.extend(perm[i : i + batch_size] for i in range(0, len(perm), batch_size))
            continue
        size = megabatch * batch_size
        for s in range(0, len(perm), size):
            chunk = perm[s : s + size]
            chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
            batches.extend(chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size))
    return batches


def order_sha256(batches: Sequence[np.ndarray]) -> str:
    """sha256 of a batch order, boundaries included: the data position is an index into it."""
    h = hashlib.sha256()
    for b in batches:
        h.update(len(b).to_bytes(4, "little"))
        h.update(np.asarray(b, dtype=np.int64).tobytes())
    return h.hexdigest()


def collate(enc: Encoded, rows: np.ndarray, pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    """(input_ids, attention_mask) int64 arrays, right-padded to the longest row."""
    rows = np.asarray(rows)
    width = int(enc.lengths[rows].max())
    ids = np.full((len(rows), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=np.int64)
    for j, r in enumerate(rows):
        a, b = enc.offsets[r], enc.offsets[r + 1]
        ids[j, : b - a] = enc.ids[a:b]
        mask[j, : b - a] = 1
    return ids, mask


def warmup_steps(total_steps: int) -> int:
    return math.ceil(WARMUP_RATIO * total_steps)


# --------------------------------------------------------------------------------- the model


def _quiet_hf() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    hf_logging.set_verbosity_error()


def load_tokenizer(source: str | Path | None = None):
    """The pinned base tokenizer, or the one saved beside a trained model."""
    _quiet_hf()
    from transformers import AutoTokenizer

    if source is None:
        return AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, local_files_only=True
        )
    return AutoTokenizer.from_pretrained(str(source))


def load_base_model(seed: int = SEED, device: str = "cpu"):
    """The pinned reranker with a fresh 4-way head, in fp32. Returns (model, load facts).

    torch.manual_seed(seed) runs first because the new head is drawn from the global RNG. The
    load must re-initialize exactly the classifier weight and bias; anything else raises.
    """
    _quiet_hf()
    import torch
    from transformers import AutoModelForSequenceClassification

    torch.manual_seed(seed)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        num_labels=len(CLASSES),
        id2label=dict(enumerate(CLASSES)),
        label2id={c: i for i, c in enumerate(CLASSES)},
        ignore_mismatched_sizes=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
        local_files_only=True,
        output_loading_info=True,
    )
    reinit = sorted(k for k, *_ in info.get("mismatched_keys", []))
    if (
        info.get("missing_keys")
        or info.get("unexpected_keys")
        or reinit
        != [
            "classifier.bias",
            "classifier.weight",
        ]
    ):
        raise RuntimeError(f"unexpected load of {MODEL_ID}: {info}")
    model.config.problem_type = "single_label_classification"
    facts = {
        "reinitialized": reinit,
        "head_init_seed": seed,
        "attention": model.config._attn_implementation,
        "classifier_pooling": model.config.classifier_pooling,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return model.to(device), facts


def make_optimizer(model):
    """AdamW: weight decay on matrices and embeddings, none on 1-D parameters (norms, biases)."""
    import torch

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for _, p in named if p.ndim >= 2], "weight_decay": WEIGHT_DECAY},
        {"params": [p for _, p in named if p.ndim < 2], "weight_decay": 0.0},
    ]
    fused = all(p.is_cuda for _, p in named) or None
    return torch.optim.AdamW(groups, lr=LR, betas=BETAS, eps=EPS, fused=fused)


def make_scheduler(optimizer, total_steps: int):
    import transformers

    return transformers.get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps(total_steps), num_training_steps=total_steps
    )


# ---------------------------------------------------------------------------------- training


@dataclass
class TrainState:
    """Where training stands: the next step (= data position) and the per-step history."""

    step: int
    losses: object  # torch tensor, one slot per step to run
    grad_norms: object
    sessions: list = field(default_factory=list)


def new_state(stop_at: int, device) -> TrainState:
    import torch

    return TrainState(
        step=0,
        losses=torch.zeros(stop_at, device=device),
        grad_norms=torch.zeros(stop_at, device=device),
    )


def save_checkpoint(
    path: Path,
    *,
    fingerprint: str,
    model,
    optimizer,
    scheduler,
    state: TrainState,
    session: dict | None = None,
) -> None:
    """Everything a resume needs, written through a .part file and a rename."""
    import torch

    step = state.step
    on_cuda = next(model.parameters()).is_cuda
    payload = {
        "fingerprint": fingerprint,
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if on_cuda else None,
        "losses": state.losses[:step].detach().cpu(),
        "grad_norms": state.grad_norms[:step].detach().cpu(),
        "sessions": json.dumps(state.sessions + ([session] if session else [])),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: Path, *, fingerprint: str, model, optimizer, scheduler, state: TrainState
) -> None:
    """Restore a checkpoint into model, optimizer, scheduler, RNG and state; refuse a foreign one."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["fingerprint"] != fingerprint:
        raise MismatchError(
            f"{path} was written by a run with another config or data (fingerprint "
            f"{str(ckpt['fingerprint'])[:12]}, requested {fingerprint[:12]}); move it away"
        )
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    torch.set_rng_state(ckpt["cpu_rng"])
    if ckpt.get("cuda_rng") is not None and next(model.parameters()).is_cuda:
        torch.cuda.set_rng_state(ckpt["cuda_rng"])
    step = int(ckpt["step"])
    state.step = step
    state.losses[:step] = ckpt["losses"][:step].to(state.losses.device)
    state.grad_norms[:step] = ckpt["grad_norms"][:step].to(state.grad_norms.device)
    state.sessions = json.loads(ckpt["sessions"])


def train_steps(
    model,
    enc: Encoded,
    labels: np.ndarray,
    batches: Sequence[np.ndarray],
    state: TrainState,
    *,
    stop_at: int,
    optimizer,
    scheduler,
    pad_id: int,
    amp: bool,
    budget=None,
    checkpoint: Callable[[], None] | None = None,
    save_every: int = 0,
    log_every: int = 200,
    log: Callable[[str], None] = print,
) -> bool:
    """Run steps state.step .. stop_at - 1. True when stop_at is reached.

    Step t trains on batches[t]: rows of `enc`, labels indexed by the same row ids. When the
    budget expires (checked after each step) or every save_every steps, checkpoint() is called;
    on expiry this returns False, and a later call with the restored state continues at the next
    step. No dropout is active, so the order of batches is the only randomness in a step.
    """
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    pin = device.type == "cuda"
    model.train()
    start = state.step
    if start < stop_at and budget is not None and budget.expired():
        return False
    loop_start = time.monotonic()
    while state.step < stop_at:
        step = state.step
        rows = batches[step]
        ids, mask = collate(enc, rows, pad_id)
        tensors = [torch.from_numpy(a) for a in (ids, mask, labels[rows].astype(np.int64))]
        if pin:
            tensors = [t.pin_memory() for t in tensors]
        ids_t, mask_t, y = (t.to(device, non_blocking=True) for t in tensors)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(input_ids=ids_t, attention_mask=mask_t).logits
        loss = F.cross_entropy(logits.float(), y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        state.losses[step] = loss.detach()
        state.grad_norms[step] = norm.detach()
        state.step = step + 1
        done = state.step
        if log_every and (done % log_every == 0 or done == stop_at):
            elapsed = time.monotonic() - loop_start
            recent = state.losses[max(0, done - log_every) : done].mean().item()
            log(
                f"[teacher] step {done:,}/{stop_at:,} loss {recent:.4f} "
                f"lr {scheduler.get_last_lr()[0]:.3e} {(done - start) / elapsed:.2f} it/s"
            )
        if done < stop_at:
            expired = budget is not None and budget.expired()
            if checkpoint is not None and (expired or (save_every and done % save_every == 0)):
                checkpoint()
            if expired:
                return False
    return True


def _versions() -> dict:
    import tokenizers
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def code_sha256() -> dict[str, str]:
    """sha256 of the files that train and score the teacher, for summaries and sidecars."""
    package = Path(__file__).resolve().parent
    return {f"src/esci_search/{name}": _sha256_file(package / name) for name in CODE_FILES}


def _lock_wait_minutes(budget) -> float:
    return max(0.5, min(30.0, budget.remaining_s() / 60 - 1.0))


def _gpu_refused(e: RuntimeError, log: Callable[[str], None]) -> bool:
    """Classify a gpu.lock refusal: False (retry later) when this project's lock is busy; raise
    GpuUnavailable when another session holds the GPU or its memory; re-raise anything else."""
    message = str(e)
    if message.startswith("GPU busy"):
        log(f"[teacher] {message}; retry later")
        return False
    if message.startswith(("GPU held by another session", "GPU preflight")):
        raise GpuUnavailable(message) from None
    raise e


def training_data(
    variant: str,
    max_len: int,
    subset_queries: int | None = None,
    *,
    log: Callable[[str], None] = print,
):
    """(frame, enc, rows, tokenizer, info) for one variant: the train split's frame and its
    cached encoding, the row ids this variant trains on, and the facts the fingerprint covers."""
    from esci_search import text

    frame = split_pairs("train")
    tokenizer = load_tokenizer()
    enc = encoded_split("train", frame, tokenizer, max_len, log=log)
    chosen = training_rows(frame, variant)
    if subset_queries:
        keep = np.unique(chosen["query_id"].to_numpy())[:subset_queries]
        chosen = chosen.filter(chosen["query_id"].is_in(keep.tolist()))
    rows = chosen["row"].to_numpy().astype(np.int64)
    labels = frame["label"].to_numpy()
    info = {
        "variant": variant,
        "split": "train",
        "fold_trained": fold_trained(variant),
        "subset_queries": subset_queries,
        "train_queries": int(chosen["query_id"].n_unique()),
        "train_pairs": len(rows),
        "label_mix": {c: int((labels[rows] == i).sum()) for i, c in enumerate(CLASSES)},
        **truncation_stats(enc, rows, max_len),
        "pairs_sha256": pairs_sha256(chosen),
        "texts_sha256": texts_sha256(chosen["query"].to_list(), chosen["doc"].to_list()),
        "train_queries_sha256": queries_sha256(chosen["query_norm"].to_list()),
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "catalog_key": text.catalog_cache_status()["key"],
    }
    return frame, enc, rows, tokenizer, info


def run_fingerprint(
    *,
    variant: str,
    epochs: int,
    max_len: int,
    sampler: str,
    info: dict,
    order: str,
    steps_total: int,
    stop_at: int,
) -> str:
    """sha256 of what decides the trained weights. Resuming and reusing require an exact match.
    Code hashes go beside it (code_sha256), so a comment edit does not orphan a checkpoint."""
    payload = {
        "recipe": recipe(max_len, sampler, epochs),
        "variant": variant,
        "seed": SEED,
        "info": info,
        "order_sha256": order,
        "steps_total": steps_total,
        "stop_at": stop_at,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def train(
    variant: str,
    *,
    epochs: int = 1,
    max_minutes: float | None = None,
    smoke: bool = False,
    tag: str = "",
    max_steps: int | None = None,
    subset_queries: int | None = None,
    max_len: int = MAX_LEN,
    sampler: str = SAMPLER,
    save_every: int = 2000,
    log_every: int = 200,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> bool:
    """Train one variant. True when it is trained (now or earlier); False to resume later.

    A finished directory counts only if its stored fingerprint equals the requested run's;
    otherwise MismatchError. Raises GpuUnavailable when another session holds the GPU.
    """
    from esci_search import gpu, jobs

    _check_variant(variant)
    if sampler not in SAMPLERS:
        raise ValueError(f"unknown sampler {sampler!r}")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if (max_steps or subset_queries) and not smoke:
        raise ValueError("max_steps and subset_queries are for smoke runs only")
    if not smoke and max_len not in MAX_LEN_CHOICES:
        raise ValueError(f"max_len must be one of {MAX_LEN_CHOICES} outside smoke runs")
    budget = jobs.Budget(max_minutes)
    session_start = time.monotonic()
    if smoke:
        subset_queries = subset_queries or SMOKE["subset_queries"]
        max_steps = max_steps or SMOKE["max_steps"]
    out = model_dir(variant, epochs, smoke, tag)
    frame, enc, rows, tokenizer, info = training_data(variant, max_len, subset_queries, log=log)
    batches = [rows[b] for b in batch_order(enc.lengths[rows], BATCH_SIZE, SEED, epochs, sampler)]
    steps_total = len(batches)
    stop_at = min(steps_total, max_steps) if max_steps else steps_total
    order = order_sha256(batches)
    fingerprint = run_fingerprint(
        variant=variant,
        epochs=epochs,
        max_len=max_len,
        sampler=sampler,
        info=info,
        order=order,
        steps_total=steps_total,
        stop_at=stop_at,
    )
    summary_path = out / "train_summary.json"
    if summary_path.exists():
        stored = json.loads(summary_path.read_text(encoding="utf-8")).get("fingerprint")
        if stored != fingerprint:
            raise MismatchError(
                f"{out} holds a finished run with another config or data (fingerprint "
                f"{str(stored)[:12]}, requested {fingerprint[:12]}). Move it away to retrain."
            )
        log(f"[teacher] {out.name}: already trained with this config ({out / 'final'})")
        return True
    log(
        f"[teacher] {out.name}: {info['train_queries']:,} queries, {info['train_pairs']:,} pairs, "
        f"{steps_total:,} steps ({epochs} epoch(s), stopping at {stop_at:,}); max_len {max_len}, "
        f"{info['truncated_share']:.1%} of pairs truncated; sampler {sampler}"
    )
    lock_t0 = time.monotonic()
    try:
        expected = min(budget.remaining_s() / 60, stop_at / EST_TRAIN_IT_S / 60 + 2)
        with gpu.lock(
            f"L6 teacher train {out.name}",
            wait_minutes=_lock_wait_minutes(budget),
            expected_minutes=expected,
        ):
            lock_wait_s = time.monotonic() - lock_t0
            return _train_locked(
                out,
                frame,
                enc,
                batches,
                tokenizer,
                info,
                variant=variant,
                epochs=epochs,
                max_len=max_len,
                sampler=sampler,
                steps_total=steps_total,
                stop_at=stop_at,
                fingerprint=fingerprint,
                budget=budget,
                smoke=smoke,
                save_every=save_every,
                log_every=log_every,
                log=log,
                session_start=session_start,
                lock_wait_s=lock_wait_s,
            )
    except RuntimeError as e:
        if isinstance(e, (MismatchError, GpuUnavailable)):
            raise
        return _gpu_refused(e, log)


def _train_locked(
    out,
    frame,
    enc,
    batches,
    tokenizer,
    info,
    *,
    variant,
    epochs,
    max_len,
    sampler,
    steps_total,
    stop_at,
    fingerprint,
    budget,
    smoke,
    save_every,
    log_every,
    log,
    session_start,
    lock_wait_s,
) -> bool:
    import torch

    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda")
    load_start = time.monotonic()
    model, load_facts = load_base_model(SEED, "cuda")
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer, steps_total)
    state = new_state(stop_at, device)
    ckpt_path = out / "ckpt.pt"
    if ckpt_path.exists():
        load_checkpoint(
            ckpt_path,
            fingerprint=fingerprint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            state=state,
        )
        log(f"[teacher] resumed at step {state.step:,} of {stop_at:,}")
    start = state.step
    setup_s = time.monotonic() - session_start - lock_wait_s
    log(
        f"[teacher] model ready in {time.monotonic() - load_start:.1f}s (setup {setup_s:.1f}s, "
        f"GPU lock wait {lock_wait_s:.0f}s)"
    )
    code = code_sha256()
    torch.cuda.reset_peak_memory_stats()
    loop_start = time.monotonic()

    def session(step: int) -> dict:
        loop_s = time.monotonic() - loop_start
        return {
            "start_step": start,
            "end_step": step,
            "lock_wait_s": round(lock_wait_s, 1),
            "setup_s": round(setup_s, 1),
            "loop_s": round(loop_s, 1),
            "it_s": round((step - start) / loop_s, 3) if loop_s > 0 else None,
            "peak_mem_mib": round(torch.cuda.max_memory_allocated() / 2**20),
            "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
            "code_sha256": code,
        }

    def checkpoint() -> None:
        save_checkpoint(
            ckpt_path,
            fingerprint=fingerprint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            state=state,
            session=session(state.step),
        )

    labels = frame["label"].to_numpy()
    finished = train_steps(
        model,
        enc,
        labels,
        batches,
        state,
        stop_at=stop_at,
        optimizer=optimizer,
        scheduler=scheduler,
        pad_id=tokenizer.pad_token_id,
        amp=True,
        budget=budget,
        checkpoint=checkpoint,
        save_every=save_every,
        log_every=log_every,
        log=log,
    )
    if not finished:
        if state.step > start:
            log(f"[teacher] time budget reached at step {state.step:,}; checkpoint saved")
        return False

    sessions = state.sessions + [session(state.step)]
    final = out / "final"
    tokenizer.model_max_length = max_len  # so the saved tokenizer truncates as training did
    model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    (final / "teacher.json").write_text(
        json.dumps(
            {
                "classes": list(CLASSES),
                "gains": GAINS,
                "template": TEMPLATE,
                "max_len": max_len,
                "score": "P(E) + 0.1 P(S) + 0.01 P(C)",
                "model": MODEL_ID,
                "revision": MODEL_REVISION,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    losses = state.losses.float().cpu().numpy()[: state.step].astype(np.float64)
    norms = state.grad_norms.float().cpu().numpy()[: state.step].astype(np.float64)
    np.save(out / "losses.npy", losses)
    np.save(out / "grad_norms.npy", norms)
    loop_total = sum(s["loop_s"] for s in sessions)
    per_epoch = len(batches) // epochs if epochs else len(batches)
    summary = {
        "system": None if smoke else system_name(variant, epochs),
        "rung": None if smoke else RUNG[variant],
        "variant": variant,
        "epochs": epochs,
        "smoke": smoke,
        "steps": state.step,
        "steps_total": steps_total,
        "warmup_steps": warmup_steps(steps_total),
        "data": info,
        "recipe": recipe(max_len, sampler, epochs),
        "deviations": DEVIATIONS,
        "load": load_facts,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "final_dir": str(final),
        "final_weights_sha256": _sha256_file(final / "model.safetensors"),
        "loss": {
            "final_last_500_steps_mean": float(losses[-500:].mean()),
            "run_mean": float(losses.mean()),
            "first_200_steps_mean": float(losses[:200].mean()),
            "last_step": float(losses[-1]),
            "by_500_steps": [
                round(float(losses[i : i + 500].mean()), 5) for i in range(0, len(losses), 500)
            ],
            "per_epoch_mean": [
                float(losses[e * per_epoch : (e + 1) * per_epoch].mean())
                for e in range(epochs)
                if len(losses[e * per_epoch : (e + 1) * per_epoch])
            ],
            "uniform_prior_reference": math.log(len(CLASSES)),
        },
        "grad_norm": {
            "median": float(np.median(norms)),
            "p95": float(np.quantile(norms, 0.95)),
            "clipped_share": float((norms > MAX_GRAD_NORM).mean()),
        },
        "it_s": round(state.step / loop_total, 3) if loop_total else None,
        "loop_seconds": round(loop_total, 1),
        "wall_seconds": round(sum(s["loop_s"] + s["setup_s"] for s in sessions), 1),
        "gpu_lock_wait_seconds": round(sum(s.get("lock_wait_s", 0.0) for s in sessions), 1),
        "gpu_minutes_per_epoch": round(per_epoch / (state.step / loop_total) / 60, 2)
        if loop_total and state.step
        else None,
        "peak_gpu_mem_mib": max(s.get("peak_mem_mib") or 0 for s in sessions),
        "peak_gpu_reserved_mib": max(s.get("peak_reserved_mib") or 0 for s in sessions),
        "sessions": sessions,
        "fingerprint": fingerprint,
        "code_sha256": code,
        "versions": _versions(),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ckpt_path.unlink(missing_ok=True)  # 1.8 GB of optimizer state; the final weights stay
    log(
        f"[teacher] {out.name} finished: {state.step:,} steps, loss (last 500 steps) "
        f"{summary['loss']['final_last_500_steps_mean']:.4f}, {summary['it_s']} it/s, "
        f"peak {summary['peak_gpu_mem_mib']:,} MiB allocated"
    )
    return True


# ------------------------------------------------------------------------------------ scoring


def distinct_inputs(enc: Encoded, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One representative per distinct model input among `rows`, and each row's index into them.

    Representatives are row ids of enc in scoring order: longest first, then by token bytes. The
    order depends only on the set of inputs, never on the order of `rows`, so the batches, and
    with them every logit bit, are the same however the candidates are shuffled.
    """
    rows = np.asarray(rows, dtype=np.int64)
    group_of: dict[bytes, int] = {}
    first: list[int] = []
    keys: list[bytes] = []
    group = np.empty(len(rows), dtype=np.int64)
    for i, r in enumerate(rows):
        k = enc.key(int(r))
        g = group_of.get(k)
        if g is None:
            g = group_of[k] = len(first)
            first.append(int(r))
            keys.append(k)
        group[i] = g
    lengths = enc.lengths[np.asarray(first, dtype=np.int64)] if first else np.zeros(0)
    order = sorted(range(len(first)), key=lambda j: (-int(lengths[j]), keys[j]))
    rank = np.empty(len(first), dtype=np.int64)
    rank[order] = np.arange(len(first))
    reps = np.asarray([first[j] for j in order], dtype=np.int64)
    return reps, rank[group]


def forward_logits(
    model,
    enc: Encoded,
    rep_rows: np.ndarray,
    pad_id: int,
    *,
    batch_tokens: int = BATCH_TOKENS,
    max_batch: int = MAX_SCORE_BATCH,
) -> np.ndarray:
    """fp32 logits (len(rep_rows), 4) for rows sorted longest first, in batches of at most
    batch_tokens padded tokens and max_batch pairs. No autocast: the logits must be fp32."""
    import torch

    device = next(model.parameters()).device
    out = np.empty((len(rep_rows), len(CLASSES)), dtype=np.float32)
    i = 0
    with torch.inference_mode():
        while i < len(rep_rows):
            width = int(enc.lengths[rep_rows[i]])
            size = max(1, min(max_batch, batch_tokens // width, len(rep_rows) - i))
            ids, mask = collate(enc, rep_rows[i : i + size], pad_id)
            logits = model(
                input_ids=torch.from_numpy(ids).to(device),
                attention_mask=torch.from_numpy(mask).to(device),
            ).logits
            if logits.dtype != torch.float32:
                raise RuntimeError(f"expected fp32 logits, got {logits.dtype}")
            out[i : i + size] = logits.cpu().numpy()
            i += size
    return out


@dataclass(frozen=True)
class TeacherScores:
    """score_pairs' result, aligned with its inputs."""

    logits: np.ndarray  # (n, 4) float32, CLASSES order
    score: np.ndarray  # (n,) float64 expected gain, the ranking score
    truncated: np.ndarray  # (n,) bool: the pair lost tokens at max_len
    n_distinct_inputs: int


def score_pairs(
    model,
    tokenizer,
    queries: Sequence[str],
    docs: Sequence[str],
    *,
    max_len: int | None = None,
    batch_tokens: int = BATCH_TOKENS,
    max_batch: int = MAX_SCORE_BATCH,
) -> TeacherScores:
    """Teacher logits and expected-gain scores for (query, doc) string pairs.

    For reuse (e.g. distillation pseudo-labels on unjudged fused candidates): pass the raw query
    and the product's text.doc_text(fields, "tbcb") string, the training inputs. max_len defaults
    to tokenizer.model_max_length, which load_teacher() sets to the training max_len. Each
    distinct token sequence is scored once, so identical inputs get identical scores. The model
    must be in fp32 (load_teacher); on CUDA the caller holds esci_search.gpu.lock.
    """
    if max_len is None:
        max_len = tokenizer.model_max_length
        if max_len > max(MAX_LEN_CHOICES):
            raise ValueError(
                f"tokenizer.model_max_length is {max_len}, not a teacher max_len: pass max_len, "
                "or use the tokenizer load_teacher() returns"
            )
    enc = encode_pairs(tokenizer, list(queries), list(docs), max_len)
    reps, inverse = distinct_inputs(enc, np.arange(len(enc)))
    rep_logits = forward_logits(
        model, enc, reps, tokenizer.pad_token_id, batch_tokens=batch_tokens, max_batch=max_batch
    )
    logits = rep_logits[inverse]
    return TeacherScores(
        logits=logits,
        score=expected_gain(logits),
        truncated=enc.full_len > max_len,
        n_distinct_inputs=len(reps),
    )


def padding_check(
    model,
    enc: Encoded,
    reps: np.ndarray,
    rep_logits: np.ndarray,
    pad_id: int,
    n: int = 64,
    seed: int = 0,
) -> dict:
    """Score n representatives alone (no padding) and compare with their batched logits.

    ModernBERT runs here on SDPA with a padding mask instead of flash-attn's unpadded path, so
    padding must not leak into real tokens: a pair's logits may differ only by float noise.
    """
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(reps), size=min(n, len(reps)), replace=False))
    alone = (
        np.concatenate([forward_logits(model, enc, reps[j : j + 1], pad_id) for j in pick])
        if len(pick)
        else np.zeros((0, len(CLASSES)), dtype=np.float32)
    )
    diff = np.abs(alone.astype(np.float64) - rep_logits[pick].astype(np.float64))
    return {
        "n_pairs": len(pick),
        "max_abs_logit_diff": float(diff.max()) if diff.size else 0.0,
        "mean_abs_logit_diff": float(diff.mean()) if diff.size else 0.0,
        "lengths": [int(enc.lengths[reps[j]]) for j in pick[:: max(1, len(pick) // 8)]],
    }


def scoring_salt(weights_sha256: str, max_len: int, tf32: bool, device_name: str) -> str:
    """sha256 of what besides the input can change a logit's bits: the checkpoint, max_len,
    the matmul precision, the batching, the device and the library versions."""
    import torch
    import transformers

    settings = {
        "weights": weights_sha256,
        "max_len": max_len,
        "tf32": tf32,
        "batch_tokens": BATCH_TOKENS,
        "max_batch": MAX_SCORE_BATCH,
        "shard_size": SHARD_SIZE,
        "device": device_name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "attention": "sdpa",
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Sharded:
    """score_sharded's result. logits is aligned with the rows asked for; reps, rep_logits and
    inverse are the distinct inputs behind it (logits == rep_logits[inverse])."""

    logits: np.ndarray
    reps: np.ndarray
    rep_logits: np.ndarray
    inverse: np.ndarray
    stats: dict


def score_sharded(
    model,
    enc: Encoded,
    rows: np.ndarray,
    pad_id: int,
    *,
    cache_dir: Path,
    salt: str,
    budget=None,
    log: Callable[[str], None] = print,
) -> Sharded | None:
    """Logits for `rows`, computed shard by shard over the distinct inputs, cached in cache_dir.

    A shard's file name carries a fingerprint of salt and its inputs, so it is reused only for
    the same inputs under the same settings. Returns None when the budget expires between shards;
    the next call resumes from the shards on disk.
    """
    reps, inverse = distinct_inputs(enc, rows)
    n_shards = max(1, -(-len(reps) // SHARD_SIZE))
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts, cached = [], 0
    started = time.monotonic()
    for s in range(n_shards):
        chunk = reps[s * SHARD_SIZE : (s + 1) * SHARD_SIZE]
        h = hashlib.sha256(salt.encode())
        for r in chunk:
            key = enc.key(int(r))
            h.update(len(key).to_bytes(4, "little"))
            h.update(key)
        path = cache_dir / f"logits-{s:04d}-{h.hexdigest()[:16]}.npy"
        if path.exists():
            logits = np.load(path)
            cached += 1
        else:
            if budget is not None and budget.expired():
                return None
            t0 = time.monotonic()
            logits = forward_logits(model, enc, chunk, pad_id)
            tmp = path.with_name(path.name + ".part")
            with open(tmp, "wb") as f:
                np.save(f, logits)
            tmp.replace(path)
            took = time.monotonic() - t0
            log(
                f"  shard {s + 1}/{n_shards}: {len(chunk):,} inputs in {took:.1f}s "
                f"({len(chunk) / took:.0f}/s)"
            )
        if logits.shape != (len(chunk), len(CLASSES)):
            raise ValueError(f"{path.name}: shape {logits.shape} for {len(chunk)} inputs")
        parts.append(logits)
    rep_logits = np.concatenate(parts) if parts else np.zeros((0, len(CLASSES)), np.float32)
    stats = {
        "n_rows": len(rows),
        "n_distinct_inputs": len(reps),
        "n_shards": n_shards,
        "n_cached_shards": cached,
        "seconds": round(time.monotonic() - started, 1),
    }
    return Sharded(rep_logits[inverse], reps, rep_logits, inverse, stats)


def within_query_ties(query_ids: np.ndarray, scores: np.ndarray, inputs: np.ndarray) -> dict:
    """Groups of rows of one query with exactly equal scores, and how many of them hold more
    than one distinct model input (ties the model did not make itself)."""
    import polars as pl

    ties = (
        pl.DataFrame({"q": query_ids, "s": scores, "k": inputs})
        .group_by("q", "s")
        .agg(pl.len().alias("n"), pl.col("k").n_unique().alias("inputs"))
        .filter(pl.col("n") > 1)
    )
    return {
        "tied_groups": ties.height,
        "tied_rows": int(ties["n"].sum()) if ties.height else 0,
        "tied_groups_with_different_inputs": int((ties["inputs"] > 1).sum()) if ties.height else 0,
    }


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def trained(variant: str, epochs: int = 1) -> tuple[dict, Path, str]:
    """(train_summary, final dir, weights sha256) of a trained variant, checked against each other."""
    out = model_dir(variant, epochs)
    summary = _read_json(out / "train_summary.json")
    if summary is None:
        raise FileNotFoundError(
            f"{out} is not trained yet: run `esci teacher train --variant {variant}"
            + (f" --epochs {epochs}`" if epochs != 1 else "`")
        )
    final = out / "final"
    sha = _sha256_file(final / "model.safetensors")
    if sha != summary.get("final_weights_sha256"):
        raise MismatchError(
            f"{final / 'model.safetensors'} (sha256 {sha[:12]}) is not the checkpoint "
            f"{out / 'train_summary.json'} recorded"
        )
    return summary, final, sha


def load_teacher(variant: str = "full", *, epochs: int = 1, device: str | None = None):
    """A trained teacher as (model, tokenizer), ready for score_pairs.

    The model is the checkpoint train_summary.json recorded (sha256 checked), in fp32 and eval
    mode, on `device` (default: cuda when available). tokenizer.model_max_length is the training
    max_len. Hold esci_search.gpu.lock while the model is on CUDA.
    """
    _quiet_hf()
    import torch
    from transformers import AutoModelForSequenceClassification

    summary, final, _ = trained(variant, epochs)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(
        str(final), attn_implementation="sdpa", dtype=torch.float32
    )
    model = model.to(device).eval()
    if {p.dtype for p in model.parameters()} != {torch.float32}:
        raise RuntimeError(f"{final} did not load in fp32")
    if [model.config.id2label[i] for i in range(len(CLASSES))] != list(CLASSES):
        raise RuntimeError(f"{final} has labels {model.config.id2label}, expected {CLASSES}")
    tokenizer = load_tokenizer(final)
    tokenizer.model_max_length = summary["recipe"]["max_length"]
    return model, tokenizer


def _output_checkpoint(variant: str, split: str, epochs: int) -> dict:
    """The checkpoint sha256 each output of (variant, split) records; None where it is absent.

    The outputs are the logits parquet and, except for a fold model's train half, the run file.
    """
    from esci_search import runs

    path = logits_path(variant, split, epochs)
    logits_meta = _read_json(path.with_suffix(".json")) if path.exists() else None
    out = {"logits": (logits_meta or {}).get("checkpoint_sha256")}
    if split != "train":
        system = system_name(variant, epochs)
        sidecar = None
        if runs.run_exists("A", split, system):
            sidecar = _read_json(runs.run_path("A", split, system).with_suffix(".json"))
        out["run"] = ((sidecar or {}).get("model_ids") or {}).get("checkpoint_sha256")
    return out


def score(
    variant: str,
    splits: Sequence[str] | None = None,
    *,
    epochs: int = 1,
    max_minutes: float | None = None,
    force: bool = False,
    tf32: bool = False,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> bool:
    """Score one trained variant's splits. True when every requested output exists and is current.

    full: dev and test run files L6-teacher. f0/f1: train (their half of L6-teacher-xfit, which
    is assembled once both halves are current) and dev (run files L6-teacher-f0/f1). Logits go to
    ESCI_DATA/artifacts/teacher/<variant>/<split>_logits.parquet. Outputs from another checkpoint
    raise MismatchError unless force=True. Raises GpuUnavailable when another session holds the GPU.
    """
    from esci_search import jobs

    _check_variant(variant)
    splits = tuple(dict.fromkeys(splits or SCORE_SPLITS[variant]))
    bad = [s for s in splits if s not in SCORE_SPLITS[variant]]
    if bad:
        raise ValueError(
            f"variant {variant} scores {', '.join(SCORE_SPLITS[variant])}, not {', '.join(bad)} "
            "(the full model trained on every train query; only the fold models score train, and "
            "only the full model scores test)"
        )
    summary, final, weights_sha = trained(variant, epochs)
    todo = []
    for split in splits:
        recorded = _output_checkpoint(variant, split, epochs)
        present = {k: v for k, v in recorded.items() if v is not None}
        if force or len(present) < len(recorded):
            todo.append(split)
        elif any(v != weights_sha for v in present.values()):
            raise MismatchError(
                f"{system_name(variant, epochs)} {split}: existing outputs were scored from another "
                f"checkpoint than {final} (sha256 {weights_sha[:12]}); rescore with --force"
            )
    budget = jobs.Budget(max_minutes)
    if todo:
        done = _score_splits(
            variant,
            todo,
            epochs=epochs,
            summary=summary,
            final=final,
            weights_sha=weights_sha,
            budget=budget,
            tf32=tf32,
            log=log,
        )
        if not done:
            return False
    else:
        log(f"[teacher] {system_name(variant, epochs)}: {', '.join(splits)} already current")
    if variant != "full" and "train" in splits:
        return assemble_xfit(epochs, log=log) or _other_half_pending(variant, epochs, log)
    return True


def _other_half_pending(variant: str, epochs: int, log) -> bool:
    other = "f1" if variant == "f0" else "f0"
    log(
        f"[teacher] {xfit_system(epochs)} waits for the {other} half: run "
        f"`esci teacher score --variant {other} --splits train`"
    )
    return True  # this variant's own work is done


def _score_splits(variant, todo, *, epochs, summary, final, weights_sha, budget, tf32, log) -> bool:
    from esci_search import gpu

    max_len = summary["recipe"]["max_length"]
    tokenizer = load_tokenizer(final)
    prepared = {}
    for split in todo:  # CPU work first, outside the GPU lock
        whole = split_pairs(split)
        enc = encoded_split(split, whole, tokenizer, max_len, log=log)  # the whole split's cache
        frame = xfit_rows(whole, variant) if split == "train" else whole
        prepared[split] = (frame, enc, frame["row"].to_numpy().astype(np.int64))
    n_rows = sum(len(p[2]) for p in prepared.values())
    lock_t0 = time.monotonic()
    try:
        with gpu.lock(
            f"L6 teacher score {variant}{_suffix(epochs)} [{','.join(todo)}]",
            wait_minutes=_lock_wait_minutes(budget),
            expected_minutes=min(budget.remaining_s() / 60, n_rows / EST_SCORE_PAIRS_S / 60 + 1),
        ):
            lock_wait_s = time.monotonic() - lock_t0
            import torch

            torch.set_float32_matmul_precision("high" if tf32 else "highest")
            model, _ = load_teacher(variant, epochs=epochs, device="cuda")
            device_name = torch.cuda.get_device_name(0)
            salt = scoring_salt(weights_sha, max_len, tf32, device_name)
            for split in todo:
                frame, enc, rows = prepared[split]
                cache = artifact_dir(variant, epochs) / "shards" / split
                log(f"[teacher] {system_name(variant, epochs)} {split}: {len(rows):,} rows")
                result = score_sharded(
                    model,
                    enc,
                    rows,
                    tokenizer.pad_token_id,
                    cache_dir=cache,
                    salt=salt,
                    budget=budget,
                    log=log,
                )
                if result is None:
                    log(f"[teacher] {split}: time budget spent; cached shards resume next run")
                    return False
                check = None
                if split == "dev":
                    check = padding_check(
                        model, enc, result.reps, result.rep_logits, tokenizer.pad_token_id
                    )
                scoring = {
                    "precision": "fp32 weights, no autocast: fp32 logits",
                    "matmul_precision": "high (TF32)" if tf32 else "highest (fp32)",
                    "attention": "sdpa with a padding mask",
                    "max_len": max_len,
                    "truncation": "longest_first",
                    "batching": (
                        f"one forward per distinct token sequence, longest first, at most "
                        f"{BATCH_TOKENS} padded tokens and {MAX_SCORE_BATCH} pairs per batch"
                    ),
                    "score_arithmetic": "softmax and weighted sum in float64 from the fp32 logits",
                    "device": device_name,
                    "lock_wait_s": round(lock_wait_s, 1),
                    "versions": _versions(),
                    "padding_check": check,
                }
                _write_outputs(
                    variant,
                    split,
                    epochs,
                    frame,
                    enc,
                    rows,
                    result,
                    summary=summary,
                    final=final,
                    weights_sha=weights_sha,
                    scoring=scoring,
                    log=log,
                )
                _clear_cache(cache)
    except RuntimeError as e:
        if isinstance(e, (MismatchError, GpuUnavailable)):
            raise
        return _gpu_refused(e, log)
    return True


def _clear_cache(cache_dir: Path) -> None:
    for path in cache_dir.glob("*.npy*"):
        path.unlink(missing_ok=True)
    try:
        cache_dir.rmdir()
    except OSError:
        pass


def _write_outputs(
    variant,
    split,
    epochs,
    frame,
    enc,
    rows,
    result: Sharded,
    *,
    summary,
    final,
    weights_sha,
    scoring,
    log,
) -> None:
    """The logits parquet (+ sidecar) and, except for a train half, the run file."""
    import polars as pl

    from esci_search import runs

    max_len = summary["recipe"]["max_length"]
    logits = result.logits
    scores = expected_gain(logits)
    scores32 = expected_gain(logits, dtype=np.float32)
    qids = frame["query_id"].to_numpy()
    inputs = result.inverse
    margins = top2_margin(logits)
    public = dict(result.stats)
    public.update(truncation_stats(enc, rows, max_len))
    public["ties_float64_score"] = within_query_ties(qids, scores, inputs)
    public["ties_if_fp32_score"] = within_query_ties(qids, scores32.astype(np.float64), inputs)
    public["top2_logit_margin"] = {
        "max": float(margins.max()),
        "p99": float(np.quantile(margins, 0.99)),
        "share_over_16": float((margins > 16).mean()),
    }
    public["predicted_class_mix"] = {
        c: int((logits.argmax(axis=1) == i).sum()) for i, c in enumerate(CLASSES)
    }
    table = pl.DataFrame(
        {
            "query_id": pl.Series(qids, dtype=pl.Int64),
            "product_id": frame["product_id"],
            **{
                f"logit_{c.lower()}": pl.Series(logits[:, i], dtype=pl.Float32)
                for i, c in enumerate(CLASSES)
            },
        }
    )
    path = logits_path(variant, split, epochs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    table.write_parquet(tmp, compression="zstd")
    tmp.replace(path)
    trained_on = (
        "every role=train query"
        if variant == "full"
        else f"the role=train queries of fold {fold_trained(variant)}"
    )
    _write_json(
        path.with_suffix(".json"),
        {
            "variant": variant,
            "epochs": epochs,
            "split": split,
            "rows": "the other fold's train candidates (cross-fit half)"
            if split == "train"
            else f"every judged {split} candidate",
            "trained_on": trained_on,
            "columns": [f"logit_{c.lower()}" for c in CLASSES],
            "checkpoint": str(final),
            "checkpoint_sha256": weights_sha,
            "parquet_sha256": _sha256_file(path),
            "n_rows": table.height,
            "stats": public,
            "scoring": scoring,
            "code_sha256": code_sha256(),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    msg = (
        f"[teacher] {variant}{_suffix(epochs)} {split}: {table.height:,} rows, "
        f"{public['n_distinct_inputs']:,} distinct inputs, {public['truncated_share']:.1%} "
        f"truncated; within-query ties {public['ties_float64_score']['tied_groups']} "
        f"({public['ties_float64_score']['tied_groups_with_different_inputs']} across different "
        f"inputs; fp32 arithmetic would give "
        f"{public['ties_if_fp32_score']['tied_groups_with_different_inputs']})"
    )
    if split == "train":
        log(msg + f"; wrote {path.name}")
        return
    run = pl.DataFrame(
        {
            "query_id": pl.Series(qids, dtype=pl.Int64),
            "product_id": frame["product_id"],
            "score": pl.Series(scores, dtype=pl.Float64),
        }
    )
    meta = {
        "rung": RUNG[variant],
        "description": (
            f"L6 teacher{'' if variant == 'full' else f' fold model {variant}'}: "
            f"{MODEL_ID}@{MODEL_REVISION[:12]} fine-tuned as a 4-class E/S/C/I classifier "
            f"({epochs} epoch(s), cross-entropy, lr 2e-5, batch 32, bf16 autocast) on "
            f"{trained_on}; input (raw query, tbcb doc text) at max_len {max_len}; score "
            "P(E) + 0.1 P(S) + 0.01 P(C) from fp32 logits"
        ),
        "config": {
            "variant": variant,
            "epochs": epochs,
            "recipe": summary["recipe"],
            "deviations": summary.get("deviations", DEVIATIONS),
            "data": summary["data"],
            "train_steps": summary["steps"],
            "train_fingerprint": summary["fingerprint"],
            "final_train_loss": summary["loss"]["final_last_500_steps_mean"],
            "scoring": scoring,
            "stats": public,
            "logits_file": str(path),
            "test_exposure": TEST_EXPOSURE,
        },
        "seed": SEED,
        "model_ids": {
            "base": MODEL_ID,
            "base_revision": MODEL_REVISION,
            "checkpoint": str(final),
            "checkpoint_sha256": weights_sha,
        },
        "code_sha256": {"scoring": code_sha256(), "training": summary.get("code_sha256")},
    }
    out = runs.write_run(
        run, protocol="A", split=split, system=system_name(variant, epochs), meta=meta
    )
    log(msg + f"; wrote {out.name}")


def assemble_xfit(
    epochs: int = 1,
    *,
    force: bool = False,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> bool:
    """Write the train run file L6-teacher-xfit from the f0 and f1 halves. True once it is current.

    Each half must come from its fold model's recorded checkpoint, the halves must cover the
    train candidates exactly once, each fold model must have trained on exactly the queries of
    its own fold (train_queries_sha256), and leakage.assert_cross_fitted must pass for both:
    no train query is scored by a model that trained on it. Returns False (nothing written) while
    a half is missing or stale.
    """
    import polars as pl

    from esci_search import leakage, runs

    halves = {}
    for v in ("f0", "f1"):
        try:
            summary, final, sha = trained(v, epochs)
        except FileNotFoundError:
            return False
        meta = _read_json(logits_path(v, "train", epochs).with_suffix(".json"))
        if meta is None or meta.get("checkpoint_sha256") != sha:
            return False
        halves[v] = (summary, final, sha)
    system = xfit_system(epochs)
    sidecar = _read_json(runs.run_path("A", "train", system).with_suffix(".json"))
    recorded = (sidecar or {}).get("model_ids") or {}
    current = all(recorded.get(f"{v}_checkpoint_sha256") == halves[v][2] for v in halves)
    if runs.run_exists("A", "train", system) and current and not force:
        log(f"[teacher] {system}: current")
        return True

    cands = runs.candidates("train").select("query_id", "product_id", "query_norm")
    folds = {q: runs.fold_of(q) for q in cands["query_norm"].unique().to_list()}
    cands = cands.with_columns(
        pl.col("query_norm").replace_strict(folds, return_dtype=pl.Int64).alias("fold")
    )
    parts, proofs, files = [], {}, {}
    for v, (summary, final, sha) in halves.items():
        k = fold_trained(v)
        path = logits_path(v, "train", epochs)
        half = pl.read_parquet(path).join(cands, on=["query_id", "product_id"], how="left")
        if half["query_norm"].null_count():
            raise ValueError(f"{path}: rows that are not train candidates")
        if (half["fold"] != 1 - k).any():
            raise leakage.LeakageError(f"{path}: {v} scored rows of its own fold {k}")
        trained_on = cands.filter(pl.col("fold") == k)
        if (
            queries_sha256(trained_on["query_norm"].to_list())
            != summary["data"]["train_queries_sha256"]
        ):
            raise MismatchError(f"{v} did not train on exactly the fold-{k} train queries")
        proofs[v] = {
            "trained_on_fold": k,
            "scores_fold": 1 - k,
            **leakage.assert_cross_fitted(
                half.select("query_norm"), trained_on.select("query_norm")
            ),
        }
        logits = half.select([f"logit_{c.lower()}" for c in CLASSES]).to_numpy()
        parts.append(
            half.select("query_id", "product_id").with_columns(
                pl.Series("score", expected_gain(logits), dtype=pl.Float64)
            )
        )
        files[v] = {"logits_file": str(path), "parquet_sha256": _sha256_file(path)}
    run = pl.concat(parts)
    if run.height != cands.height:
        raise ValueError(f"the halves hold {run.height:,} rows for {cands.height:,} candidates")
    meta = {
        "rung": XFIT_RUNG,
        "description": (
            "L6 teacher, cross-fitted on train: each train candidate scored by the fold model "
            "that did not train on its query (f0 trained on fold 0 and scores fold 1; f1 the "
            "reverse); score P(E) + 0.1 P(S) + 0.01 P(C) from fp32 logits"
        ),
        "config": {
            "epochs": epochs,
            "recipe": halves["f0"][0]["recipe"],
            "deviations": halves["f0"][0].get("deviations", DEVIATIONS),
            "folds": "runs.fold_of(query_norm), salt esci-fold-v1",
            "cross_fit_proof": proofs,
            "halves": files,
            "train_fingerprints": {v: halves[v][0]["fingerprint"] for v in halves},
            "test_exposure": TEST_EXPOSURE,
        },
        "seed": SEED,
        "model_ids": {
            "base": MODEL_ID,
            "base_revision": MODEL_REVISION,
            **{f"{v}_checkpoint": str(halves[v][1]) for v in halves},
            **{f"{v}_checkpoint_sha256": halves[v][2] for v in halves},
        },
        "code_sha256": {
            "assembly": code_sha256(),
            **{f"training_{v}": halves[v][0].get("code_sha256") for v in halves},
        },
    }
    path = runs.write_run(run, protocol="A", split="train", system=system, meta=meta)
    log(
        f"[teacher] wrote {path.name}: {run.height:,} rows; cross-fit proof "
        + "; ".join(
            f"{v}: {p['scored']:,} scored queries vs {p['trained']:,} trained, shared 0"
            for v, p in proofs.items()
        )
    )
    return True


# ---------------------------------------------------------------------------------- the gate


GATE_METRICS = (("ndcg", True), ("ndcg@10", True), ("irrelevant@4", False), ("exact_p@4", True))
FALLBACK_BASELINES = ("L4-readme-s1", "L2-bge-small-zs")


def gate(
    system: str | None = None,
    baselines: Sequence[str] | None = None,
    *,
    epochs: int = 1,
    B: int | None = None,
) -> dict:
    """Plan 2.3 week-3 gate on dev: the teacher must beat the best zero-shot cross-encoder (L3)
    on full-list nDCG with a paired cluster-bootstrap 95% CI excluding 0 (stats, clusters =
    query_norm, B 10,000, seed 0). Without an L3 dev run it compares with FALLBACK_BASELINES and
    says so. Irrelevant@4, Exact-P@4 and nDCG@10 differences are reported beside it.
    """
    from esci_search import evaluator, runs, stats

    system = system or system_name("full", epochs)
    labels = runs.labels("dev")
    query_norm = runs.candidates("dev").select("query_id", "query_norm").unique()

    def per_query(name: str):
        pq = evaluator.evaluate_frame(runs.read_run("A", "dev", name), labels, cutoffs=(4, 10))
        return pq.sort("query_id")

    dev_dir = config.runs_dir() / "A" / "dev"
    available = sorted(p.stem for p in dev_dir.glob("*.parquet"))
    l3 = [s for s in available if s.startswith("L3-")]
    if baselines:
        basis = "baselines given by the caller"
    elif l3:
        means = {s: evaluator.aggregate(per_query(s))["ndcg"] for s in l3}
        baselines = [max(means, key=means.get)]
        listed = ", ".join(f"{s} {m:.4f}" for s, m in means.items())
        basis = f"best L3 run on dev by full-list nDCG ({listed})"
    else:
        baselines = [s for s in FALLBACK_BASELINES if s in available]
        basis = (
            "no L3 run on dev yet, so the gate compares with the L4 README recipe (seed 1) and "
            "the zero-shot bge-small bi-encoder instead; rerun `esci teacher gate` once L3 exists"
        )
    teacher = per_query(system).join(query_norm, on="query_id", how="left")
    if teacher["query_norm"].null_count():
        raise ValueError("dev queries without a query_norm")
    result = {
        "split": "dev",
        "gain_table": "linear_corrected (E 1, S 0.1, C 0.01, I 0)",
        "system": system,
        "system_sha256": (_read_json(dev_dir / f"{system}.json") or {}).get("sha256"),
        "teacher": evaluator.aggregate(teacher),
        "basis": basis,
        "l3_runs_on_dev": l3,
        "bootstrap": {
            "B": B or stats.B_DEFAULT,
            "seed": stats.SEED_DEFAULT,
            "clusters": "query_norm",
            "level": 0.95,
        },
        "comparisons": [],
    }
    for name in baselines:
        base = per_query(name)
        if not teacher["query_id"].equals(base["query_id"]):
            raise ValueError(f"{system} and {name} cover different dev queries")
        row = {
            "baseline": name,
            "baseline_sha256": (_read_json(dev_dir / f"{name}.json") or {}).get("sha256"),
        }
        for metric, higher_is_better in GATE_METRICS:
            a, b = teacher[metric], base[metric]
            ok = (a.is_not_null() & b.is_not_null()).to_numpy()
            boot = stats.cluster_paired_bootstrap(
                a.to_numpy()[ok].astype(np.float64),
                b.to_numpy()[ok].astype(np.float64),
                teacher["query_norm"].to_numpy()[ok],
                B=B or stats.B_DEFAULT,
            )
            row[metric] = {
                "teacher": boot.mean_a,
                "baseline": boot.mean_b,
                "diff": boot.diff,
                "ci95": [boot.ci_low, boot.ci_high],
                "p_value": boot.p_value,
                "n": boot.n,
                "n_clusters": boot.n_clusters,
                "sd_d": boot.sd_d,
                "teacher_better": (boot.ci_low > 0) if higher_is_better else (boot.ci_high < 0),
            }
        row["gate_pass"] = bool(row["ndcg"]["ci95"][0] > 0)
        result["comparisons"].append(row)
    result["gate_pass_all"] = bool(result["comparisons"]) and all(
        r["gate_pass"] for r in result["comparisons"]
    )
    return result
