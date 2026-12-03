"""Day-1 install smoke test: every library on the critical path, exercised on this machine.

Agent-scaffolded. Run it with `uv run esci smoke`. Each check prints PASS or FAIL with a detail,
and the run continues past failures so you see the whole picture at once. The cross-encoder
checks download cross-encoder/ms-marco-MiniLM-L6-v2 (~90 MB) on first use.
"""

from __future__ import annotations

import importlib
import itertools
import os
import platform
import tempfile
from pathlib import Path

PAIRS = [
    ("wireless mouse", "Logitech M185 Wireless Mouse, 2.4GHz with USB Receiver"),
    ("wireless mouse", "USB-C Charging Cable, 6 ft, Braided"),
    ("wireless mouse", "Wired Optical Mouse with 3 Buttons"),
    ("energy bar without nuts", "Nut-Free Chocolate Chip Granola Bars, 12 Count"),
    ("energy bar without nuts", "Almond Peanut Butter Protein Bars, 12 Count"),
    ("energy bar without nuts", "Stainless Steel Water Bottle, 32 oz"),
    ("gluten free bread", "Gluten-Free Sandwich Bread, Whole Grain, 18 oz"),
    ("gluten free bread", "Whole Wheat Bread, 20 oz Loaf"),
    ("4k hdmi cable 10 ft", "HDMI 2.1 Cable 10 ft, 4K 120Hz, Braided"),
    ("4k hdmi cable 10 ft", "VGA Monitor Cable 6 ft"),
]

MODULES = (
    "numpy", "pyarrow", "polars", "bm25s", "Stemmer", "faiss", "lightgbm", "pytrec_eval",
    "torch", "transformers", "sentence_transformers", "onnx", "onnxruntime",
)

CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def check_versions() -> str:
    found, missing = [], []
    for name in MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            missing.append(name)
            continue
        found.append(f"{name} {getattr(module, '__version__', '?')}")
    if missing:
        raise ImportError("missing: " + ", ".join(missing))
    return f"Python {platform.python_version()}; " + "; ".join(found)


def check_cpu() -> str:
    detail = [platform.platform(), f"os.cpu_count()={os.cpu_count()}"]
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        detail.append(f"cgroup cpu.max={quota.read_text().strip()}")
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text()
        for flag in ("avx512_vnni", "avx_vnni", "amx_int8", "avx512f", "avx2"):
            detail.append(f"{flag}={'yes' if flag in text else 'no'}")
    else:
        detail.append(f"processor={platform.processor()}")
    return ", ".join(detail)


def check_bm25s() -> str:
    import bm25s
    import Stemmer

    corpus = [title for _, title in PAIRS]
    stemmer = Stemmer.Stemmer("english")
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(corpus, stopwords="en", stemmer=stemmer))
    docs, scores = retriever.retrieve(bm25s.tokenize(["wireless mouse"], stemmer=stemmer), k=2)
    top = corpus[int(docs[0][0])]
    if "Wireless Mouse" not in top:
        raise AssertionError(f"unexpected top hit {top!r}")
    return f"top hit {top!r}, score {float(scores[0][0]):.3f}"


def check_faiss() -> str:
    import faiss
    import numpy as np

    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((2000, 64), dtype=np.float32)
    index = faiss.IndexHNSWFlat(64, 32)
    index.hnsw.efSearch = 64
    index.add(vectors)
    _, ids = index.search(vectors[:10], 1)
    hits = int((ids[:, 0] == np.arange(10)).sum())
    if hits < 9:
        raise AssertionError(f"only {hits}/10 self-hits")
    return f"HNSW32 self-hits {hits}/10, omp threads {faiss.omp_get_max_threads()}"


def check_lightgbm() -> str:
    import lightgbm as lgb
    import numpy as np

    rng = np.random.default_rng(0)
    n_queries, per_query = 30, 10
    x = rng.standard_normal((n_queries * per_query, 4))
    y = np.clip(np.round(x[:, 0] + 1.5), 0, 3).astype(int)  # I=0, C=1, S=2, E=3, driven by x0
    model = lgb.LGBMRanker(
        objective="lambdarank",
        label_gain=[0.0, 0.01, 0.1, 1.0],
        n_estimators=30,
        min_child_samples=5,
        verbose=-1,
    )
    model.fit(x, y, group=[per_query] * n_queries)
    importance = model.feature_importances_.tolist()
    if max(range(4), key=importance.__getitem__) != 0:
        raise AssertionError(f"feature 0 should dominate, importances {importance}")
    return f"lambdarank fits with the ESCI label_gain; importances {importance}"


def check_pytrec_eval() -> str:
    import pytrec_eval

    qrels = {"q1": {"a": 3, "b": 0, "c": 1}}
    run = {"q1": {"a": 3.0, "b": 2.0, "c": 1.0}}
    value = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg"}).evaluate(run)["q1"]["ndcg"]
    # Grade-as-gain: DCG = 3 + 0/log2(3) + 1/2 = 3.5; IDCG = 3 + 1/log2(3) = 3.6309.
    if abs(value - 0.96394) > 1e-4:
        raise AssertionError(f"ndcg {value}, expected 0.96394")
    return f"ndcg {value:.5f} matches the hand value 0.96394"


def check_sentence_transformers() -> str:
    import numpy as np
    from sentence_transformers import CrossEncoder

    scores = np.asarray(CrossEncoder(CROSS_ENCODER).predict(PAIRS))
    top = PAIRS[int(np.argmax(scores[:3]))][1]
    return f"CrossEncoder.predict ok; top title for 'wireless mouse': {top!r}"


def _export_onnx(model, args: tuple, path: Path, input_names: list[str]) -> str:
    import torch

    axes = {name: {0: "batch", 1: "seq"} for name in input_names}
    axes["logits"] = {0: "batch"}
    errors = []
    for dynamo in (False, True):
        try:
            torch.onnx.export(
                model, args, str(path),
                input_names=input_names, output_names=["logits"],
                dynamic_axes=axes, opset_version=17, dynamo=dynamo,
            )
            return f"torch.onnx.export(dynamo={dynamo})"
        except Exception as e:  # noqa: BLE001 - aggregate failures from both independent exporters
            errors.append(f"dynamo={dynamo}: {type(e).__name__}: {e}")
    raise RuntimeError(" | ".join(errors))


def check_onnx_int8() -> str:
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(CROSS_ENCODER)
    model = AutoModelForSequenceClassification.from_pretrained(CROSS_ENCODER).eval()
    encoded = tokenizer(
        [q for q, _ in PAIRS], [t for _, t in PAIRS],
        padding=True, truncation=True, max_length=64, return_tensors="pt",
    )
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in encoded]
    with torch.no_grad():
        reference = model(**{n: encoded[n] for n in names}).logits.squeeze(-1).numpy()

    feeds = {n: encoded[n].numpy() for n in names}
    lines = []
    with tempfile.TemporaryDirectory(prefix="esci-smoke-", ignore_cleanup_errors=True) as tmp:
        fp32, int8 = Path(tmp) / "ce.onnx", Path(tmp) / "ce.int8.onnx"
        lines.append(_export_onnx(model, tuple(encoded[n] for n in names), fp32, names))
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True)
        for label, path, tolerance in (("fp32", fp32, 1e-3), ("int8", int8, None)):
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            logits = session.run(None, feeds)[0].squeeze(-1)
            del session
            diff = float(np.max(np.abs(logits - reference)))
            if tolerance is not None and diff > tolerance:
                raise AssertionError(f"{label}: max |logit diff| {diff:.2e} > {tolerance}")
            # Pairs come in query groups of 3, 3, 2, 2: compare rankings within each query.
            starts = (0, 3, 6, 8, 10)
            flips = sum(
                int(np.argmax(logits[a:b]) != np.argmax(reference[a:b]))
                for a, b in itertools.pairwise(starts)
            )
            lines.append(f"{label} max |logit diff| {diff:.2e}, top-1 changed in {flips}/4 queries")
    return "; ".join(lines)


CHECKS = (
    ("versions", check_versions),
    ("cpu", check_cpu),
    ("bm25s", check_bm25s),
    ("faiss", check_faiss),
    ("lightgbm", check_lightgbm),
    ("pytrec_eval", check_pytrec_eval),
    ("sentence-transformers", check_sentence_transformers),
    ("onnx export + int8", check_onnx_int8),
)


def run() -> int:
    failures = 0
    for name, check in CHECKS:
        try:
            print(f"PASS  {name}: {check()}", flush=True)
        except Exception as e:  # noqa: BLE001 - report every failed diagnostic before returning failure
            failures += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}", flush=True)
    print(f"{len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    return 1 if failures else 0
