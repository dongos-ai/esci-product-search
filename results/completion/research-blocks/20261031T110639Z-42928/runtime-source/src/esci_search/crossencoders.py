"""Rung L3: strong zero-shot cross-encoders score the judged candidates on raw logits.

Agent-written (2026-10-28). Three pretrained rerankers read (raw query, product string) pairs and
score every judged candidate of a split, with no ESCI training on our side:
cross-encoder/ms-marco-MiniLM-L6-v2 and -L12-v2 (MS MARCO passage ranking, 2021) and
BAAI/bge-reranker-v2-m3 (568M parameters, multilingual, 2024). The plan's rule
(search-portfolio-plan.md 2.3) is that every fine-tuning gain is measured against the best of
them, never against BM25: without a strong zero-shot reranker, the gain credited to ESCI
fine-tuning is inflated. docs/study/crossencoders.md explains every choice.

The product side is text.doc_texts(text.product_frame(...), "tbc"), the canonical string the
trained rungs read ("Title. Brand: X. Color: Y."), joined to the candidates by product_id. The
score is the raw fp32 logit of the single-logit head, never a sigmoid: every metric is
tie-aware, and sigmoid saturation or bf16/fp16 outputs manufacture ties.

Each split is deduplicated by the model-input token key (input_ids and token_type_ids after
truncation): every distinct input is scored once and its logit gathered back to all of its rows,
so token-identical pairs tie exactly whatever batch they would have landed in. Distinct inputs
are scored longest first, in shards cached on disk, so a job cut short by --max-minutes resumes;
a shard is reused only for the same pairs under the same settings (cache_salt). The dedupe and
shard helpers are zeroshot.py's (L2).

Precision and max_length per model were set by probe() and are frozen in CROSS_ENCODERS; the
probe's evidence is copied into every sidecar.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Hashable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from esci_search import config, gpu, jobs, runs, text
from esci_search.zeroshot import (
    GpuUnavailable,
    default_device,
    device_facts,
    encode_sharded,
    model_inputs,
)

if TYPE_CHECKING:
    import numpy as np
    import polars as pl

RUNG = "L3"
QUERY_FIELD = "query"  # the raw query text from runs.candidates(), unmodified
TEMPLATE = "tbc"  # text.TEMPLATES: title, brand, color, with the "Brand: " / "Color: " labels
TEMPLATE_LABELS = True
SEPARATOR = "\x00"  # joins query and document into one pair string (dedupe keys, shard cache)
SHARD_SIZE = 16_384  # distinct inputs per cached logit shard; the budget is checked between shards
DEFAULT_SPLITS = ("dev", "test")

# The max_length rule (bge-reranker-v2-m3): the smallest of MAX_LENGTHS that truncates at most
# MAX_TRUNCATED_SHARE of the pairs, in every split. The MiniLMs use 128 (results/audit.json).
MAX_LENGTHS = (128, 256, 512)
MAX_TRUNCATED_SHARE = 1e-4
# The precision rule (bge-reranker-v2-m3): full fp32 ("highest") unless scoring dev + test would
# take more than PRECISION_BUDGET_MINUTES of GPU time at that precision; then TF32 ("high").
PRECISION_BUDGET_MINUTES = 40.0
TIMING_PAIRS = 2_000
GAIN_TABLE = "linear_corrected"
CODE_FILES = ("crossencoders.py", "commands/crossencoders.py")  # under src/esci_search/

Encoder = Callable[[list[str]], "np.ndarray | None"]
InputKey = Callable[[list[str]], list[Hashable]]


class MismatchError(RuntimeError):
    """The cached weights are not the pinned file, or a check on the inputs failed."""


@dataclass(frozen=True)
class CrossEncoderSpec:
    """A pretrained single-logit cross-encoder pinned to one Hugging Face commit and one file.

    test_exposure says whether the model's training data can contain the ESCI US Task-1 test.
    The plan labels an outside model whose data hasn't been checked "possibly
    test-contaminated" (search-portfolio-plan.md 2.3), and every test claim carries the label.
    """

    key: str
    model_id: str
    revision: str
    revision_date: str
    weights_sha256: str  # model.safetensors at `revision`
    system: str
    max_length: int
    matmul_precision: str  # torch.set_float32_matmul_precision: "highest" (fp32) or "high" (TF32)
    batch_size: int
    minutes_per_split: float  # for the GPU ledger's expected end only
    max_length_note: str
    precision_note: str
    trained_on: str
    test_exposure: str
    anchor: str = "no published number on this scale (plan 2.3)"

    @property
    def tf32(self) -> bool:
        return self.matmul_precision != "highest"

    def description(self) -> str:
        """The run sidecar's description, built from the spec so it can't drift from the recipe."""
        precision = "TF32 matmuls" if self.tf32 else "full fp32 matmuls (no TF32)"
        return (
            f"Zero-shot cross-encoder {self.model_id}@{self.revision[:12]}, trained on "
            f"{self.trained_on}. Input: (raw query, text.doc_text {TEMPLATE!r}: "
            f"'Title. Brand: X. Color: Y.'), max_length {self.max_length}, longest_first. "
            f"Score: raw logit of the single-logit head (no sigmoid), fp32 weights, {precision}, "
            f"stored as float64. Anchor: {self.anchor}. ESCI test exposure: {self.test_exposure}."
        )

    def recipe(self) -> dict:
        """Everything that defines this rung's scores, catalog aside (see run_recipe)."""
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "weights_sha256": self.weights_sha256,
            "head": "single logit (num_labels 1); the score is the raw logit, no activation",
            "query": f"raw {QUERY_FIELD!r} from runs.candidates(), unmodified",
            "document": (
                f"text.doc_texts(text.product_frame(...), {TEMPLATE!r}, labels={TEMPLATE_LABELS})"
            ),
            "pair": "tokenizer(query, document): the model's own pair template",
            "max_length": self.max_length,
            "truncation": "longest_first",
            "dtype": "float32 weights and activations, no autocast",
            "matmul_precision": self.matmul_precision,
            "dedupe": "one forward pass per distinct (input_ids, token_type_ids) after truncation",
            "score_storage": "fp32 logit widened to float64",
        }


_MINILM_MAX_LENGTH = (
    "128, as the task fixed it: results/audit.json counts 6.4e-5 of train+dev and 7.2e-5 of test "
    "(raw query, tbc) pairs above 128 tokens of this tokenizer (byte-identical for L6 and L12)"
)
_MINILM_PRECISION = "full fp32 ('highest'): about a minute per split on the GPU"
_MSMARCO = "MS MARCO passage ranking (the sentence-transformers v2 cross-encoders)"

CROSS_ENCODERS = {
    spec.key: spec
    for spec in (
        CrossEncoderSpec(
            key="minilm-l6",
            model_id="cross-encoder/ms-marco-MiniLM-L6-v2",
            revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
            revision_date="2026-08-09 (README only)",
            weights_sha256="821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
            system="L3-msmarco-minilm-l6",
            max_length=128,
            matmul_precision="highest",
            batch_size=256,
            minutes_per_split=1.0,
            max_length_note=_MINILM_MAX_LENGTH,
            precision_note=_MINILM_PRECISION,
            trained_on=_MSMARCO,
            test_exposure=(
                "none possible: trained on MS MARCO, and the weights predate ESCI's 2022 "
                "release. pytorch_model.bin (LFS sha256 3ae17b87...) was uploaded 2021-04-15 "
                "and never replaced; the model.safetensors we load (821d1aa6...) is its "
                "2024-12-12 conversion"
            ),
        ),
        CrossEncoderSpec(
            key="minilm-l12",
            model_id="cross-encoder/ms-marco-MiniLM-L12-v2",
            revision="7b0235231ca2674cb8ca8f022859a6eba2b1c968",
            revision_date="2025-08-29 (README link only; the L4 base revision)",
            weights_sha256="1ed84b90cdf3518f76ec9bb93a16f97887eea7c4e7ee5dfb03cc297e394fbbc3",
            system="L3-msmarco-minilm-l12",
            max_length=128,
            matmul_precision="highest",
            batch_size=256,
            minutes_per_split=1.5,
            max_length_note=_MINILM_MAX_LENGTH,
            precision_note=_MINILM_PRECISION,
            trained_on=_MSMARCO,
            anchor=(
                "none comparable: a community model card reports 0.8340 for it zero-shot on the "
                "US test (title input, its own evaluator); our input is tbc"
            ),
            test_exposure=(
                "none possible: trained on MS MARCO, and the weights predate ESCI's 2022 "
                "release. pytorch_model.bin (LFS sha256 207bb14d...) has been in the repo since "
                "2021-08-05; the model.safetensors we load (1ed84b90...) is its 2024-12-12 "
                "conversion"
            ),
        ),
        CrossEncoderSpec(
            key="bge-m3",
            model_id="BAAI/bge-reranker-v2-m3",
            revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
            revision_date="2024-06-24 (metadata only; weights uploaded 2024-03-16 to 03-19)",
            weights_sha256="d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286",
            system="L3-bge-reranker-v2-m3",
            max_length=256,  # from probe(): see max_length_note
            matmul_precision="highest",  # from probe(): see precision_note
            batch_size=128,
            minutes_per_split=4.0,
            max_length_note=(
                "256 by the rule (at most 0.01% of pairs truncated, in every split): its own "
                "tokenizer puts 26 of 337,293 train, 6 of 82,360 dev and 19 of 181,701 test "
                "pairs above 128 tokens (7.7e-5, 7.3e-5, 1.05e-4) and none above 256. Pooled "
                "over dev + test (9.5e-5), 128 would have passed"
            ),
            precision_note=(
                "full fp32 ('highest') by the rule: 2,000 dev pairs took 3.31 s at 'highest' "
                "(603.5 pairs/s) and 2.02 s at 'high' (TF32, 988.0 pairs/s) on the RTX 5070 Ti, "
                "so dev + test (264,061 rows) projects to 7.3 GPU-minutes, under the 40-minute "
                "budget. TF32 would have moved the logits by up to 0.060 (mean 0.0011) on a "
                "range of [-11.0, 7.9]"
            ),
            trained_on=(
                "multilingual retrieval data, initialized from bge-m3 (XLM-RoBERTa-large, 568M)"
            ),
            test_exposure=(
                "cannot be ruled out, so possibly test-contaminated: released 2024-03, after "
                "ESCI and its test labels went public in 2022. The card's list ('a mixture of "
                "multilingual datasets': bge-m3-data, quora, fever) sits in a fine-tuning "
                "section shared with the LLM rerankers and is not attributed to this model; "
                "none of the named sources is ESCI or Amazon, but the base bge-m3's pre-training "
                "data (MTP, mC4, xP3, CC-News, ...) is not itemized"
            ),
        ),
    )
}


# ------------------------------------------------------------------------------ inputs


def attach_documents(candidates: pl.DataFrame, products: pl.DataFrame) -> pl.DataFrame:
    """(query_id, product_id, query, doc): each candidate with its canonical product string.

    candidates: query_id, product_id, query. products: product_id plus the cleaned template
    fields (text.product_frame() columns). Joined on product_id only, so neither row order nor
    the other candidates matter. Raises if a candidate has no product row, or a query or a
    document is empty or contains SEPARATOR.
    """
    import polars as pl

    fields = list(text.TEMPLATES[TEMPLATE])
    wanted = candidates.select("product_id").unique()
    docs = products.select("product_id", *fields).join(wanted, on="product_id", how="semi")
    docs = docs.select("product_id", text.doc_texts(docs, TEMPLATE, TEMPLATE_LABELS).alias("doc"))
    frame = candidates.select("query_id", "product_id", QUERY_FIELD).join(
        docs, on="product_id", how="left"
    )
    missing = frame["doc"].null_count()
    if missing:
        raise MismatchError(f"{missing} candidates have no product row in the catalog")
    for column in (QUERY_FIELD, "doc"):
        values = frame[column]
        if values.null_count() or (values == "").any():
            raise MismatchError(f"a candidate has a missing or empty {column}")
        if values.str.contains(SEPARATOR, literal=True).any():
            raise MismatchError(f"a {column} contains the pair separator {SEPARATOR!r}")
    return frame.select("query_id", "product_id", pl.col(QUERY_FIELD).alias("query"), "doc")


def candidate_pairs(split: str) -> pl.DataFrame:
    """attach_documents() for every judged candidate of the split, from the cleaned catalog."""
    fields = list(text.TEMPLATES[TEMPLATE])
    return attach_documents(runs.candidates(split), text.product_frame(columns=fields))


def pair_strings(frame: pl.DataFrame) -> list[str]:
    """query + SEPARATOR + doc for each row: the unit the dedupe and the shard cache work on."""
    return [q + SEPARATOR + d for q, d in zip(frame["query"].to_list(), frame["doc"].to_list())]


def split_pairs(strings: list[str]) -> tuple[list[str], list[str]]:
    queries, docs = [], []
    for s in strings:
        q, d = s.split(SEPARATOR, 1)
        queries.append(q)
        docs.append(d)
    return queries, docs


class PairTokens:
    """The model input of each pair string, as a hashable key, plus its untruncated length.

    Called on a list of pair strings, it returns for each the bytes of its input_ids (int32) and
    token_type_ids (int8) after longest_first truncation at max_length: exactly what make_scorer
    feeds the model, minus the padding. Equal keys are one model input, which the scoring path
    scores once. It also records each string's untruncated length, special tokens included, so
    truncation can be counted (truncation()) and inputs sorted by length (kept_length()).
    """

    def __init__(self, tokenizer, max_length: int, chunk: int = 4096):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chunk = chunk
        self.full_length: dict[str, int] = {}

    def _encode(self, strings: list[str], truncate: bool):
        queries, docs = split_pairs(strings)
        kwargs = {"truncation": "longest_first", "max_length": self.max_length} if truncate else {}
        return self.tokenizer(queries, docs, padding=False, return_attention_mask=False, **kwargs)

    def __call__(self, strings: list[str]) -> list[bytes]:
        import numpy as np

        keys: list[bytes] = []
        for start in range(0, len(strings), self.chunk):
            chunk = strings[start : start + self.chunk]
            encoded = self._encode(chunk, truncate=False)
            ids, types = encoded["input_ids"], encoded.get("token_type_ids")
            long = [i for i, row in enumerate(ids) if len(row) > self.max_length]
            if long:  # rare: re-encode those pairs with truncation, as the scorer will
                cut = self._encode([chunk[i] for i in long], truncate=True)
                cut_types = cut.get("token_type_ids")
                for j, i in enumerate(long):
                    self.full_length[chunk[i]] = len(ids[i])
                    ids[i] = cut["input_ids"][j]
                    if types is not None:
                        types[i] = cut_types[j]
            for i, (string, row) in enumerate(zip(chunk, ids)):
                self.full_length.setdefault(string, len(row))
                row_types = [0] * len(row) if types is None else types[i]
                keys.append(
                    np.asarray(row, dtype=np.int32).tobytes()
                    + np.asarray(row_types, dtype=np.int8).tobytes()
                )
        return keys

    def kept_length(self, string: str) -> int:
        """Tokens the model sees for a string already keyed: min(untruncated, max_length)."""
        return min(self.full_length[string], self.max_length)

    def truncation(self, strings: list[str]) -> dict:
        """How many of these (already keyed) pair strings max_length truncates, with quantiles."""
        import numpy as np

        lengths = np.fromiter((self.full_length[s] for s in strings), np.int64, len(strings))
        unique = set(strings)
        distinct = np.fromiter((self.full_length[s] for s in unique), np.int64, len(unique))
        n_cut = int((lengths > self.max_length).sum())
        return {
            "max_length": self.max_length,
            "pairs": int(lengths.size),
            "pairs_truncated": n_cut,
            "share_truncated": n_cut / lengths.size if lengths.size else 0.0,
            "distinct_pair_strings": int(distinct.size),
            "distinct_pair_strings_truncated": int((distinct > self.max_length).sum()),
            "untruncated_tokens": _quantiles(lengths),
        }


def _quantiles(x: np.ndarray) -> dict:
    import numpy as np

    if not x.size:
        return {}
    q = {f"p{p}": float(np.quantile(x, p / 100, method="inverted_cdf")) for p in (50, 90, 99)}
    return {"mean": float(x.mean()), **q, "max": int(x.max())}


# ------------------------------------------------------------------------------ scoring


def score_pairs(
    frame: pl.DataFrame,
    encode: Encoder,
    *,
    input_key: InputKey | None = None,
    length: Callable[[str], int] = len,
) -> tuple[pl.DataFrame, dict] | None:
    """Raw-logit scores for the (query_id, product_id) rows of frame (which also has query, doc).

    encode maps a list of pair strings (query + SEPARATOR + doc) to an (n, 1) array of logits,
    or returns None when its time budget ran out (then this returns None too). Every distinct
    model input (zeroshot.model_inputs under input_key; without one, every distinct string) is
    scored once, longest first by `length`, and gathered back to its rows, so no row order is
    assumed and identical inputs get bit-identical scores. Returns (query_id, product_id, score)
    in frame's row order, and stats, including the within-query exact ties and whether any of
    them joins different inputs.
    """
    import numpy as np
    import polars as pl

    strings = pair_strings(frame)
    reps, codes, n_strings = model_inputs(strings, input_key)
    lengths = np.fromiter((length(r) for r in reps), dtype=np.int64, count=len(reps))
    order = np.lexsort((np.arange(len(reps)), -lengths))  # longest first, then the sorted reps
    logits = encode([reps[i] for i in order])
    if logits is None:
        return None
    logits = np.asarray(logits)
    if logits.shape != (len(reps), 1):
        raise ValueError(f"encode returned shape {logits.shape} for {len(reps)} inputs")
    by_input = np.empty(len(reps), dtype=np.float64)
    by_input[order] = logits[:, 0].astype(np.float64)
    if not np.isfinite(by_input).all():
        raise ValueError("the model returned NaN or infinite logits")
    scores = by_input[codes]

    out = frame.select("query_id", "product_id").with_columns(
        pl.Series("score", scores, dtype=pl.Float64)
    )
    ties = (
        out.with_columns(pl.Series("input", codes), frame["doc"].alias("doc"))
        .group_by("query_id", "score")
        .agg(
            pl.len().alias("n"),
            pl.col("input").n_unique().alias("inputs"),
            pl.col("doc").n_unique().alias("docs"),
            pl.col("product_id").sort().alias("products"),
        )
        .filter(pl.col("n") > 1)
        .sort("query_id", "score")
    )
    mixed = ties.filter(pl.col("inputs") > 1)
    stats = {
        "n_rows": frame.height,
        "n_queries": frame["query_id"].n_unique(),
        "n_pair_strings": n_strings,
        "n_inputs": len(reps),
        "logit_min": float(by_input.min()) if len(reps) else None,
        "logit_max": float(by_input.max()) if len(reps) else None,
        # Within-query exact ties: rows of one query with exactly equal scores.
        "tied_groups": ties.height,
        "tied_rows": int(ties["n"].sum()) if ties.height else 0,
        "tied_groups_with_different_docs": ties.filter(pl.col("docs") > 1).height,
        "tied_groups_with_different_inputs": mixed.height,
        "tied_groups_with_different_inputs_examples": [
            {"query_id": int(q), "product_ids": list(p)}
            for q, p in mixed.select("query_id", "products").head(5).iter_rows()
        ],
    }
    return out, stats


def make_scorer(model, tokenizer, max_length: int, batch_size: int) -> Encoder:
    """list of pair strings -> (n, 1) float32 raw logits, batch by batch as given.

    Pass the strings longest first (score_pairs does): each batch is padded to its longest
    member. The returned function's .tally counts batches, real and padded tokens and the
    seconds spent, for the throughput record.
    """
    import numpy as np
    import torch

    device = next(model.parameters()).device
    tally = {"batches": 0, "pairs": 0, "tokens": 0, "padded_tokens": 0, "seconds": 0.0}

    def score(strings: list[str]) -> np.ndarray:
        out = np.empty((len(strings), 1), dtype=np.float32)
        start = time.monotonic()
        with torch.inference_mode():
            for s in range(0, len(strings), batch_size):
                queries, docs = split_pairs(strings[s : s + batch_size])
                features = tokenizer(
                    queries,
                    docs,
                    padding=True,
                    truncation="longest_first",
                    max_length=max_length,
                    return_tensors="pt",
                )
                mask = features["attention_mask"]
                tally["tokens"] += int(mask.sum())
                tally["padded_tokens"] += int(mask.numel())
                logits = model(**features.to(device)).logits
                if logits.dtype != torch.float32 or tuple(logits.shape) != (len(queries), 1):
                    raise RuntimeError(
                        f"expected ({len(queries)}, 1) fp32 logits, got "
                        f"{tuple(logits.shape)} {logits.dtype}"
                    )
                out[s : s + len(queries), 0] = logits[:, 0].cpu().numpy()
                tally["batches"] += 1
        tally["pairs"] += len(strings)
        tally["seconds"] += time.monotonic() - start
        return out

    score.tally = tally
    return score


# ------------------------------------------------------------------------------- the model


def _quiet_hf() -> None:
    import os

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    hf_logging.set_verbosity_error()


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def code_sha256() -> dict[str, str]:
    """sha256 of the files that score L3, recorded in every sidecar beside the recipe."""
    package = Path(__file__).resolve().parent
    return {f"src/esci_search/{name}": _sha256_file(package / name) for name in CODE_FILES}


def _cached_file(spec: CrossEncoderSpec, filename: str) -> Path | None:
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(spec.model_id, filename, revision=spec.revision)
    return Path(path) if isinstance(path, str) else None


def load_tokenizer(spec: CrossEncoderSpec):
    """The pinned tokenizer, from the local HF cache when present."""
    _quiet_hf()
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(
            spec.model_id, revision=spec.revision, local_files_only=True
        )
    except OSError:  # not cached yet: fetch exactly the pinned commit
        return AutoTokenizer.from_pretrained(spec.model_id, revision=spec.revision)


def load_model(spec: CrossEncoderSpec, device: str):
    """(model, tokenizer): the pinned model in fp32 eval mode on device, its weights checked.

    Sets torch's float32 matmul precision to the spec's. Raises MismatchError when the cached
    model.safetensors is not the file the spec pins, or the head is not a single logit.
    """
    _quiet_hf()
    import torch
    from transformers import AutoModelForSequenceClassification

    torch.set_float32_matmul_precision(spec.matmul_precision)
    tokenizer = load_tokenizer(spec)
    kwargs = {"revision": spec.revision, "dtype": torch.float32}
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            spec.model_id, local_files_only=True, **kwargs
        )
    except OSError:
        model = AutoModelForSequenceClassification.from_pretrained(spec.model_id, **kwargs)
    weights = _cached_file(spec, "model.safetensors")
    found = _sha256_file(weights) if weights else None
    if found != spec.weights_sha256:
        raise MismatchError(
            f"{spec.model_id}@{spec.revision[:12]}: model.safetensors sha256 {found} is not the "
            f"pinned {spec.weights_sha256}"
        )
    if model.config.num_labels != 1:
        raise MismatchError(f"{spec.model_id} has {model.config.num_labels} labels, expected 1")
    model = model.float().eval().to(device)
    dtypes = {p.dtype for p in model.parameters()}
    if dtypes != {torch.float32}:
        raise MismatchError(f"{spec.model_id} parameters are {dtypes}, expected float32 only")
    return model, tokenizer


def describe_model(model, tokenizer, spec: CrossEncoderSpec) -> dict:
    """The facts about a loaded model that decide its logits, for the sidecar and cache salt."""
    import torch
    import transformers

    cfg = model.config
    tokenizer_file = _cached_file(spec, "tokenizer.json")
    return {
        "architecture": type(model).__name__,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "num_labels": cfg.num_labels,
        "attention": getattr(cfg, "_attn_implementation", None),
        "tokenizer": type(tokenizer).__name__,
        "tokenizer_json_sha256": _sha256_file(tokenizer_file) if tokenizer_file else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }


# ---------------------------------------------------------------------- run files and cache


def run_recipe(spec: CrossEncoderSpec, catalog_key: dict) -> dict:
    """spec.recipe() plus the cleaned catalog's key: new catalog text makes the runs stale."""
    return {**spec.recipe(), "catalog": catalog_key}


def cache_salt(
    spec: CrossEncoderSpec, catalog_key: dict, facts: dict, device: dict, batch_size: int
) -> str:
    """sha256 of everything besides the pair strings that can change a logit's bits.

    The recipe, the catalog key, the loaded model's facts (library versions, attention kernel,
    matmul precision), the device and the batch size: batch composition alone moves fp32
    logits in their last bits. Every shard's file name is fingerprinted with it, so a job
    resumed under any other setting rescores instead of mixing shards.
    """
    settings = {
        "recipe": run_recipe(spec, catalog_key),
        "model": facts,
        "device": device,
        "batch_size": batch_size,
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _model_dir(spec: CrossEncoderSpec) -> Path:
    return config.artifacts_dir() / "crossencoders" / f"{spec.key}@{spec.revision[:12]}"


def _cache_dir(spec: CrossEncoderSpec, split: str) -> Path:
    return _model_dir(spec) / split


def probe_path(spec: CrossEncoderSpec) -> Path:
    return _model_dir(spec) / "probe.json"


def _clear_cache(cache_dir: Path) -> None:
    for path in cache_dir.glob("*.npy*"):
        path.unlink(missing_ok=True)
    try:
        cache_dir.rmdir()
    except OSError:
        pass  # something else is in there: leave it


def is_current(spec: CrossEncoderSpec, split: str, catalog_key: dict) -> bool:
    """True when the split's run file exists and was written with this exact recipe."""
    path = runs.run_path("A", split, spec.system)
    sidecar = path.with_suffix(".json")
    if not (path.exists() and sidecar.exists()):
        return False
    written = json.loads(sidecar.read_text(encoding="utf-8")).get("config", {}).get("recipe")
    return written == run_recipe(spec, catalog_key)


def _read_probe(spec: CrossEncoderSpec) -> dict | None:
    try:
        return json.loads(probe_path(spec).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def score_split(
    spec: CrossEncoderSpec,
    split: str,
    encode: Encoder,
    tokens: PairTokens,
    salt: str,
    *,
    budget: jobs.Budget | None = None,
    log: Callable[[str], None] = print,
) -> tuple[pl.DataFrame, dict, dict, dict] | None:
    """(scores, stats, truncation, seconds) for one split, or None when the budget ran out.

    Logits go through the shard cache keyed by salt, so a call cut short resumes where it
    stopped. Nothing is written to the runs directory here.
    """
    start = time.monotonic()
    frame = candidate_pairs(split)
    seconds: dict[str, float] = {"load_pairs": round(time.monotonic() - start, 2)}
    shard_stats: dict[str, int] = {}
    log(
        f"[l3] {spec.system} {split}: {frame.height:,} rows, "
        f"{frame['query_id'].n_unique():,} queries"
    )

    def keyed(strings: list[str]) -> list[Hashable]:
        t0 = time.monotonic()
        keys = tokens(strings)
        seconds["tokenize"] = round(time.monotonic() - t0, 2)
        return keys

    def sharded(strings: list[str]):
        t0 = time.monotonic()
        tally: dict[str, int] = {}
        out = encode_sharded(
            strings, encode, _cache_dir(spec, split), "pairs", salt,
            budget=budget, shard_size=SHARD_SIZE, log=log, tally=tally,
        )  # fmt: skip
        seconds["score"] = round(time.monotonic() - t0, 2)
        shard_stats.update(n_shards=tally["shards"], n_cached_shards=tally["cached"])
        return out

    result = score_pairs(frame, sharded, input_key=keyed, length=tokens.kept_length)
    if result is None:
        log(f"[l3] {spec.system} {split}: time budget spent; cached shards resume next run")
        return None
    scores, stats = result
    truncation = tokens.truncation(pair_strings(frame))
    seconds["split_total"] = round(time.monotonic() - start, 2)
    return scores, {**stats, **shard_stats}, truncation, seconds


def _write_split(
    spec: CrossEncoderSpec,
    split: str,
    encode: Encoder,
    tokens: PairTokens,
    *,
    catalog_key: dict,
    facts: dict,
    device: str,
    device_info: dict,
    batch_size: int,
    salt: str,
    budget: jobs.Budget,
    log: Callable[[str], None],
) -> bool:
    tally = getattr(encode, "tally", None)
    before = dict(tally) if tally else None
    result = score_split(spec, split, encode, tokens, salt, budget=budget, log=log)
    if result is None:
        return False
    scores, stats, truncation, seconds = result
    throughput = None
    if tally and tally["seconds"] > before["seconds"]:
        took = tally["seconds"] - before["seconds"]
        pairs = tally["pairs"] - before["pairs"]
        real = tally["tokens"] - before["tokens"]
        padded = tally["padded_tokens"] - before["padded_tokens"]
        throughput = {
            "scored_inputs": pairs,
            "model_seconds": round(took, 2),
            "inputs_per_s": round(pairs / took, 1),
            "tokens_per_s": round(real / took, 1),
            "padding_share": round(1 - real / padded, 4) if padded else 0.0,
        }
    meta = {
        "rung": RUNG,
        "description": spec.description(),
        "model_ids": [spec.model_id],
        "model_revisions": {spec.model_id: spec.revision},
        "seed": None,  # deterministic inference, nothing sampled
        "code_sha256": code_sha256(),
        "config": {
            "recipe": run_recipe(spec, catalog_key),
            "model": facts,
            "device": device,
            "device_facts": device_info,
            "batch_size": batch_size,
            "cache_salt": salt,
            "trained_on": spec.trained_on,
            "test_exposure": spec.test_exposure,
            "revision_date": spec.revision_date,
            "selection": {
                "max_length": spec.max_length_note,
                "matmul_precision": spec.precision_note,
                "probe": _read_probe(spec),
            },
            "truncation": truncation,
            "stats": stats,
            "seconds": seconds,
            "throughput": throughput,
        },
    }
    path = runs.write_run(scores, protocol="A", split=split, system=spec.system, meta=meta)
    rate = f", {throughput['inputs_per_s']:,.0f} inputs/s" if throughput else ""
    log(
        f"[l3] {spec.system} {split}: wrote {path.name} in {seconds['split_total']:.1f}s"
        f"{rate} ({stats['n_rows']:,} rows = {stats['n_inputs']:,} distinct inputs; "
        f"{truncation['pairs_truncated']} pairs truncated at {spec.max_length}; "
        f"{stats['tied_groups']} within-query tied groups, "
        f"{stats['tied_groups_with_different_docs']} with different documents, "
        f"{stats['tied_groups_with_different_inputs']} with different model inputs; "
        f"{stats['n_cached_shards']} of {stats['n_shards']} shards from the cache)"
    )
    return True


def run_crossencoder(
    spec: CrossEncoderSpec,
    splits: list[str],
    *,
    device: str | None = None,
    batch_size: int | None = None,
    budget: jobs.Budget | None = None,
    force: bool = False,
    keep_cache: bool = False,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> bool:
    """Write the Protocol A run file of spec for each split. True once every split is written.

    A split is skipped when its run file carries the current recipe (catalog included), unless
    force is set. Logit shards stay cached until the whole call is DONE, so repeating a call
    that ended PARTIAL, forced or not, never rescores what is already on disk.
    """
    if not spec.max_length or spec.max_length not in MAX_LENGTHS:
        raise MismatchError(f"{spec.key}: max_length {spec.max_length} is not set; run probe()")
    budget = budget or jobs.Budget(None)
    catalog_key = text.catalog_cache_status()["key"]
    todo = []
    for split in splits:
        if force or not is_current(spec, split, catalog_key):
            todo.append(split)
        else:
            log(f"[l3] {spec.system} {split}: run file is current, skipped")
    if todo:
        device = device or default_device()
        batch_size = batch_size or spec.batch_size
        with ExitStack() as stack:
            if device.startswith("cuda"):
                wait = min(30.0, max(budget.remaining_s() / 60, 0.1))
                job = f"L3 crossencoders {spec.key} [{','.join(todo)}]"
                try:
                    stack.enter_context(
                        gpu.lock(
                            job,
                            wait_minutes=wait,
                            expected_minutes=spec.minutes_per_split * len(todo) + 1,
                        )
                    )
                except RuntimeError as e:  # busy, another session's hold, the memory preflight
                    raise GpuUnavailable(str(e)) from None
            start = time.monotonic()
            model, tokenizer = load_model(spec, device)
            facts = describe_model(model, tokenizer, spec)
            device_info = device_facts(device)
            salt = cache_salt(spec, catalog_key, facts, device_info, batch_size)
            log(
                f"[l3] loaded {spec.model_id}@{spec.revision[:12]} on {device} "
                f"({device_info['name']}) in {time.monotonic() - start:.1f}s: "
                f"{facts['parameters'] / 1e6:.1f}M parameters, attention {facts['attention']}, "
                f"matmul precision {facts['float32_matmul_precision']}, max_length "
                f"{spec.max_length}, batch {batch_size}, cache salt {salt[:12]}"
            )
            encode = make_scorer(model, tokenizer, spec.max_length, batch_size)
            tokens = PairTokens(tokenizer, spec.max_length)
            for split in todo:
                if budget.expired():
                    return False
                done = _write_split(
                    spec,
                    split,
                    encode,
                    tokens,
                    catalog_key=catalog_key,
                    facts=facts,
                    device=device,
                    device_info=device_info,
                    batch_size=batch_size,
                    salt=salt,
                    budget=budget,
                    log=log,
                )
                if not done:
                    return False
    if not keep_cache:
        for split in splits:
            _clear_cache(_cache_dir(spec, split))
    return True


# ---------------------------------------------------------------------------------- probe


def length_table(spec: CrossEncoderSpec, splits=("train", "dev", "test")) -> dict:
    """Untruncated (raw query, tbc) pair lengths in the spec's own tokenizer, per split.

    For each candidate max_length: how many pairs it would truncate, and the share. CPU only.
    """
    import numpy as np

    tokenizer = load_tokenizer(spec)
    tokens = PairTokens(tokenizer, max(MAX_LENGTHS))
    out: dict = {"tokenizer": spec.model_id, "revision": spec.revision, "splits": {}}
    for split in splits:
        strings = pair_strings(candidate_pairs(split))
        tokens(sorted(set(strings)))
        lengths = np.fromiter((tokens.full_length[s] for s in strings), np.int64, len(strings))
        out["splits"][split] = {
            "pairs": int(lengths.size),
            "untruncated_tokens": _quantiles(lengths),
            "over": {str(m): int((lengths > m).sum()) for m in MAX_LENGTHS},
            "share_over": {str(m): float((lengths > m).mean()) for m in MAX_LENGTHS},
        }
    return out


def choose_max_length(table: dict) -> int | None:
    """The smallest MAX_LENGTHS entry whose share of truncated pairs is at most
    MAX_TRUNCATED_SHARE in every split of the table, or None if none qualifies."""
    for m in MAX_LENGTHS:
        if all(s["share_over"][str(m)] <= MAX_TRUNCATED_SHARE for s in table["splits"].values()):
            return m
    return None


def time_precisions(
    spec: CrossEncoderSpec,
    max_length: int,
    *,
    n_pairs: int = TIMING_PAIRS,
    precisions=("highest", "high"),
    device: str = "cuda",
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> dict:
    """Seconds to score n_pairs random dev inputs at each float32 matmul precision.

    The pairs are a seeded sample of distinct dev pair strings, scored longest first at the
    spec's batch size, as the real job does, after one warm-up batch per precision. Also
    reports how far TF32 moves the logits. The caller holds the GPU lock.
    """
    import numpy as np
    import torch

    model, tokenizer = load_model(spec, device)
    strings = sorted(set(pair_strings(candidate_pairs("dev"))))
    rng = np.random.default_rng(seed)
    sample = [strings[i] for i in sorted(rng.choice(len(strings), n_pairs, replace=False))]
    tokens = PairTokens(tokenizer, max_length)
    tokens(sample)
    sample.sort(key=lambda s: (-tokens.kept_length(s), s))
    out: dict = {"pairs": n_pairs, "seed": seed, "batch_size": spec.batch_size,
                 "max_length": max_length, "device": torch.cuda.get_device_name(device),
                 "precisions": {}}  # fmt: skip
    logits = {}
    for precision in precisions:
        torch.set_float32_matmul_precision(precision)
        scorer = make_scorer(model, tokenizer, max_length, spec.batch_size)
        scorer(sample[: spec.batch_size])  # warm-up: kernel selection, allocator
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits[precision] = scorer(sample)[:, 0].astype(np.float64)
        torch.cuda.synchronize()
        took = time.perf_counter() - t0
        out["precisions"][precision] = {
            "seconds": round(took, 3),
            "pairs_per_s": round(n_pairs / took, 1),
            "tokens_per_s": round(sum(tokens.kept_length(s) for s in sample) / took, 1),
            "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        }
        log(f"[l3] {spec.key} timing at {precision}: {took:.2f}s for {n_pairs:,} pairs")
    torch.set_float32_matmul_precision(spec.matmul_precision)
    if len(logits) == 2:
        a, b = (logits[p] for p in precisions)
        diff = np.abs(a - b)
        out["tf32_vs_fp32"] = {
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "logit_range": [float(a.min()), float(a.max())],
        }
    return out


def probe(
    spec: CrossEncoderSpec,
    *,
    timing: bool = True,
    n_pairs: int = TIMING_PAIRS,
    device: str | None = None,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> dict:
    """Measure what the max_length and precision rules need, apply them, and save the evidence.

    Lengths: every judged train, dev and test pair in the spec's tokenizer (CPU). Timing:
    n_pairs dev pairs at "highest" and "high" on the GPU, under the GPU lock, projected to the
    dev + test row count. Writes probe_path(spec) and returns the record, whose "decision"
    holds the two rules' outcomes. The spec's frozen values are set from it by hand, so a
    later probe can never silently change a recipe.
    """
    started = time.monotonic()
    table = length_table(spec)
    max_length = choose_max_length(table)
    record = {
        "model_id": spec.model_id,
        "revision": spec.revision,
        "rules": {
            "max_length": (
                f"smallest of {list(MAX_LENGTHS)} with at most {MAX_TRUNCATED_SHARE:.2%} of "
                "pairs truncated in every split"
            ),
            "matmul_precision": (
                f"'highest' unless dev + test would take more than {PRECISION_BUDGET_MINUTES:g} "
                "GPU-minutes at it, else 'high' (TF32)"
            ),
        },
        "lengths": table,
        "decision": {"max_length": max_length},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256": code_sha256(),
    }
    log(f"[l3] {spec.key}: max_length rule picks {max_length}")
    if timing:
        if max_length is None:
            raise MismatchError("no max_length satisfies the truncation rule")
        device = device or default_device()
        rows = sum(table["splits"][s]["pairs"] for s in DEFAULT_SPLITS)
        with ExitStack() as stack:
            try:
                stack.enter_context(
                    gpu.lock(f"L3 probe {spec.key}", wait_minutes=30.0, expected_minutes=3)
                )
            except RuntimeError as e:  # busy, another session's hold, the memory preflight
                raise GpuUnavailable(str(e)) from None
            timing_record = time_precisions(
                spec, max_length, n_pairs=n_pairs, device=device, log=log
            )
        for t in timing_record["precisions"].values():
            t["projected_dev_test_minutes"] = round(rows / t["pairs_per_s"] / 60, 2)
        highest = timing_record["precisions"]["highest"]["projected_dev_test_minutes"]
        record["timing"] = {**timing_record, "dev_test_rows": rows}
        record["decision"]["matmul_precision"] = (
            "highest" if highest <= PRECISION_BUDGET_MINUTES else "high"
        )
        log(
            f"[l3] {spec.key}: dev + test projected at {highest:.1f} GPU-minutes in full fp32; "
            f"precision rule picks {record['decision']['matmul_precision']!r}"
        )
    record["seconds"] = round(time.monotonic() - started, 1)
    path = probe_path(spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(path)
    return record


# --------------------------------------------------------------------------------- report

L2_SYSTEMS = ("L2-minilm-l12-zs", "L2-bge-small-zs")
L4_SYSTEMS = tuple(f"L4-readme-s{s}" for s in (1, 2, 3)) + tuple(
    f"L4-readme-h400-s{s}" for s in (1, 2, 3)
)
REPORT_METRICS = ("ndcg", "ndcg@10", "irrelevant@4", "exact_p@4", "dcg@10")


def report(split: str = "dev", systems=None, *, bootstrap: bool = True) -> dict:
    """Tie-aware Protocol A metrics (linear_corrected gains) for L3 and its neighbours on dev.

    Never test: test labels are read only through a ledgered family read. Systems without a
    run file are listed as missing. With bootstrap, every system is compared with the best L3
    on dev full-list nDCG by the paired bootstrap clustered by normalized query (stats.py
    defaults: B 10,000, seed 0); "best" is picked on this same dev split.
    """
    import polars as pl

    from esci_search import evaluator, stats, zeroshot

    if split == "test":
        raise PermissionError("test labels are sealed: L3 reports dev (or train) only")
    l3 = [s.system for s in CROSS_ENCODERS.values()]
    systems = list(systems or (*L2_SYSTEMS, *l3, *L4_SYSTEMS))
    labels = runs.labels(split)
    norms = (
        runs.candidates(split).select("query_id", "query_norm", "source").unique("query_id")
        .sort("query_id")
    )  # fmt: skip
    gains = evaluator.GAINS[GAIN_TABLE]
    out: dict = {"split": split, "gain_table": GAIN_TABLE, "systems": {}, "missing": []}
    per_query: dict[str, pl.DataFrame] = {}
    for system in systems:
        if not runs.run_exists("A", split, system):
            out["missing"].append(system)
            continue
        run = runs.read_run("A", split, system)
        frame = evaluator.evaluate_frame(run, labels, gains, cutoffs=(4, 10))
        agg = evaluator.aggregate(frame)
        sidecar = json.loads(
            runs.run_path("A", split, system).with_suffix(".json").read_text(encoding="utf-8")
        )
        by_source = (
            frame.join(norms.select("query_id", "source"), on="query_id")
            .group_by("source")
            .agg(pl.len().alias("n"), pl.col("ndcg").mean())
            .sort("source")
        )
        out["systems"][system] = {
            "n": agg["n"],
            "n_zero_idcg": agg.get("n_zero_idcg"),
            "excluded": agg["excluded"],
            **{m: agg[m] for m in REPORT_METRICS},
            "spearman": zeroshot.within_query_spearman(run, labels)["mean_rho"],
            "ndcg_by_source": {s: (n, v) for s, n, v in by_source.iter_rows()},
            "rung": sidecar.get("rung"),
            "sha256": sidecar.get("sha256"),
            "created_utc": sidecar.get("created_utc"),
        }
        per_query[system] = frame.sort("query_id")
    present = [s for s in l3 if s in out["systems"]]
    if bootstrap and present:
        best = max(present, key=lambda s: out["systems"][s]["ndcg"])
        out["best_l3"] = best
        b = per_query[best]
        if not b["query_id"].equals(norms["query_id"]):
            raise ValueError(f"{best} does not cover exactly the {split} queries")
        clusters = norms["query_norm"].to_numpy()
        for system, frame in per_query.items():
            if system == best:
                continue
            if not frame["query_id"].equals(b["query_id"]):
                raise ValueError(f"{system} and {best} cover different queries")
            res = stats.cluster_paired_bootstrap(frame["ndcg"].to_numpy(), b["ndcg"].to_numpy(),
                                                 clusters)  # fmt: skip
            out["systems"][system]["ndcg_minus_best_l3"] = {
                "diff": res.diff, "ci_low": res.ci_low, "ci_high": res.ci_high,
                "p_value": res.p_value, "sd_d": res.sd_d, "n_clusters": res.n_clusters,
            }  # fmt: skip
    return out


def format_report(rep: dict) -> str:
    """The report as a markdown table."""
    lines = [
        (
            f"{rep['split']}, {rep['gain_table']} gains, tie-aware; n = queries. Δ vs "
            f"{rep.get('best_l3', '-')}: paired bootstrap clustered by query_norm, 95% CI."
        ),
        "",
        "| System | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 | Spearman | Δ nDCG vs best L3 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for system, r in rep["systems"].items():
        d = r.get("ndcg_minus_best_l3")
        delta = f"{d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]" if d else "-"
        lines.append(
            f"| {system} | {r['n']:,} | {r['ndcg']:.4f} | {r['ndcg@10']:.4f} | "
            f"{r['irrelevant@4']:.4f} | {r['exact_p@4']:.4f} | {r['spearman']:.4f} | {delta} |"
        )
    if rep["missing"]:
        lines += ["", f"No {rep['split']} run file: {', '.join(rep['missing'])}"]
    return "\n".join(lines)
