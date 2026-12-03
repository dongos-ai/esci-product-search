"""Separate canonical CUDA FP32 student scores; CPU ONNX deployment stays separate.

The committed prospective scoring policy fixes this backend before relevance selection.
Use ``parity`` on64 complete dev queries before ``score``; class-CE requires its own gate.
No labels are projected, and no CUDA API is called when importing this module.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import config, jobs, runs, student, teacher, text

BACKEND = "torch-cuda-fp32"
TAG = "cuda-fp32"
ATOL = RTOL = 1e-5
BATCH_SIZE = 20


class IncompleteQuery(Exception):
    """Budget expired between forward chunks; never commit partial-query predictions."""


def _threads(threads):
    student._threads(threads)
    os.environ["POLARS_MAX_THREADS"] = str(threads)
    os.environ["NUMBA_NUM_THREADS"] = str(threads)


def _budget(minutes):
    if (
        isinstance(minutes, bool)
        or not isinstance(minutes, (int, float))
        or not (math.isfinite(minutes) and 0 < minutes <= 8)
    ):
        raise ValueError("a positive cooperative budget of at most8 minutes is required")
    return jobs.Budget(minutes)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _input_digest(group):
    return _digest(group.select("query_id", "product_id", "query", "doc").to_dicts())


def _read_cached_query(path, contract, group, snapshot=None):
    parquet, record = Path(path).with_suffix(".parquet"), Path(path).with_suffix(".json")
    capture = Path.read_bytes if snapshot is None else snapshot.capture
    proof = json.loads(capture(record))
    expected = {
        "format": "esci-cuda-query-v1",
        "contract": contract,
        "inputs": _input_digest(group),
    }
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("query cache backend/identity/input contract mismatch")
    raw = capture(parquet)
    if hashlib.sha256(raw).hexdigest() != proof.get("sha256"):
        raise ValueError("query cache checksum mismatch")
    saved = pl.read_parquet(io.BytesIO(raw))
    if saved.schema != {
        "query_id": pl.Int64,
        "product_id": pl.String,
        "score": pl.Float64,
    } or not saved.select("query_id", "product_id").equals(group.select("query_id", "product_id")):
        raise ValueError("query cache rows/keys/order/schema mismatch")
    values = saved["score"].to_numpy()
    if values.shape != (group.height,) or not np.isfinite(values).all():
        raise ValueError("cached scores must be finite scalars with exact query coverage")
    return values


def cached_query(path, contract, group, compute):
    """One ordered whole query is committed only after finite score and key checks."""
    path = Path(path)
    parquet, record = path.with_suffix(".parquet"), path.with_suffix(".json")
    expected = {
        "format": "esci-cuda-query-v1",
        "contract": contract,
        "inputs": _input_digest(group),
    }
    if record.exists():
        values = _read_cached_query(path, contract, group)
    else:
        # A parquet without its final JSON is an uncommitted interrupted result, never reused.
        values = np.asarray(compute(), dtype=np.float64)
        if values.shape != (group.height,) or not np.isfinite(values).all():
            raise ValueError("one finite scalar score per input row required; invalid shape")
        saved = group.select("query_id", "product_id").with_columns(pl.Series("score", values))
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = parquet.with_name(parquet.name + ".part")
        saved.write_parquet(temporary, compression="zstd")
        os.replace(temporary, parquet)
        _write(record, {**expected, "sha256": sha256(parquet)})
    if values.shape != (group.height,) or not np.isfinite(values).all():
        raise ValueError("cached scores must be finite scalars with exact query coverage")
    return values


def parity_summary(records):
    """Fixed elementwise tolerance plus every within-query order/tie/top1 difference."""
    changed, max_abs, max_rel, passed, n_pairs = [], 0.0, 0.0, True, 0
    seen = set()
    for row in records:
        qid, pids = row["query_id"], row["product_ids"]
        cpu = np.asarray(row["cpu_scores"], dtype=np.float64)
        cuda = np.asarray(row["cuda_scores"], dtype=np.float64)
        if (
            qid in seen
            or not pids
            or len(pids) != len(set(pids))
            or cpu.shape != (len(pids),)
            or cuda.shape != cpu.shape
            or not np.isfinite(cpu).all()
            or not np.isfinite(cuda).all()
        ):
            raise ValueError(
                "parity requires unique complete queries and finite aligned scalar scores"
            )
        seen.add(qid)
        errors = np.abs(cuda - cpu)
        max_abs = max(max_abs, float(errors.max()))
        max_rel = max(max_rel, float((errors / np.maximum(np.abs(cpu), 1e-12)).max()))
        passed = passed and bool(np.all(errors <= ATOL + RTOL * np.abs(cpu)))
        n_pairs += len(pids)
        rank_cpu = 1 + (cpu[None, :] > cpu[:, None]).sum(axis=1)
        rank_cuda = 1 + (cuda[None, :] > cuda[:, None]).sum(axis=1)
        ranks = [
            {"product_id": p, "cpu": int(a), "cuda": int(b)}
            for p, a, b in zip(pids, rank_cpu, rank_cuda, strict=True)
            if a != b
        ]
        ties, flips = [], []
        for i in range(len(pids)):
            for j in range(i + 1, len(pids)):
                a, b = int(np.sign(cpu[i] - cpu[j])), int(np.sign(cuda[i] - cuda[j]))
                if a != b:
                    pair = {"a": pids[i], "b": pids[j], "cpu_relation": a, "cuda_relation": b}
                    (ties if a == 0 or b == 0 else flips).append(pair)
        top_cpu = [p for p, s in zip(pids, cpu, strict=True) if s == cpu.max()]
        top_cuda = [p for p, s in zip(pids, cuda, strict=True) if s == cuda.max()]
        if ranks or ties or flips or top_cpu != top_cuda:
            changed.append(
                {
                    "query_id": qid,
                    "rank_changes": ranks,
                    "tie_changes": ties,
                    "order_flips": flips,
                    "top1_cpu": top_cpu,
                    "top1_cuda": top_cuda,
                }
            )
    return {
        "pass": bool(passed and records),
        "atol": ATOL,
        "rtol": RTOL,
        "relative_error_denominator_floor": 1e-12,
        "n_queries": len(records),
        "n_pairs": n_pairs,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "changed_queries": changed,
        "claim": "numeric agreement, not bit-identical scores or relevance equivalence",
    }


def _input_paths(split):
    return {
        "prepared_sha256": config.prepared_dir()
        / ("us_train_dev.parquet" if split == "dev" else "us_test_candidates.parquet"),
        "catalog_sha256": text.products_clean_path(),
        "catalog_meta_sha256": text.products_clean_path().with_suffix(".json"),
    }


def load_inputs(split, template):
    """Original sorted texts/order with projected candidates and candidate-only document hydration."""
    if split not in ("dev", "test"):
        raise ValueError("canonical scoring permits dev/test only")
    if template not in text.TEMPLATES or not text.catalog_cache_status()["fresh"]:
        raise ValueError("unknown template or stale cleaned catalog; no implicit rebuild")
    paths = _input_paths(split)
    hashes = {name: sha256(path) for name, path in paths.items()}
    scan = pl.scan_parquet(paths["prepared_sha256"])
    if split == "dev":
        scan = scan.filter(pl.col("role") == "dev")
    frame = scan.select("query_id", "product_id", "query", "query_norm").collect()
    if (
        not frame.height
        or frame.select(pl.any_horizontal(pl.all().is_null()).any()).item()
        or frame.select(pl.struct("query_id", "product_id").is_duplicated().any()).item()
        or frame.select("query_id", "query", "query_norm").unique().height
        != frame["query_id"].n_unique()
    ):
        raise ValueError("nonempty, unique, nonnull candidates and consistent query text required")
    ids = frame["product_id"].unique()
    products = (
        pl.scan_parquet(paths["catalog_sha256"])
        .filter(pl.col("product_id").is_in(ids.implode()))
        .select("product_id", text.doc_text_expr(template).alias("doc"))
        .collect(engine="streaming")
    )
    if products["product_id"].is_duplicated().any():
        raise ValueError("catalog product IDs are not unique")
    frame = frame.join(products, on="product_id", how="left").sort("query_id", "product_id")
    if frame["doc"].null_count():
        raise ValueError("candidate product is absent from cleaned catalog")
    if hashes != {name: sha256(path) for name, path in paths.items()}:
        raise ValueError("candidate/catalog inputs changed during projection")
    return frame, hashes


@contextmanager
def numerical_mode():
    """Explicit eager FP32 settings, restored for callers; never use autocast."""
    import torch

    precision = torch.get_float32_matmul_precision()
    matmul_tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        raise ValueError("canonical FP32 scoring refuses an active autocast context")
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def cuda_info():
    """Called only inside the machine lock, never during import or CPU-only tests."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; never silently fall back to CPU canonical scores")
    p = torch.cuda.get_device_properties(0)
    return {
        "device": "cuda:0",
        "name": p.name,
        "capability": [p.major, p.minor],
        "total_memory": p.total_memory,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }


@contextmanager
def gpu_session(minutes):
    from esci_search import gpu

    _budget(minutes)
    holder = gpu.ledger_holder()
    if holder is None:
        raise RuntimeError("GPU ledger is missing/unreadable; set GPU_LEDGER to the shared ledger")
    if not holder.lower().startswith(("nobody", gpu.LEDGER_TAG)):
        raise RuntimeError(f"GPU held by another session: {holder}")
    with (
        gpu.lock("canonical student CUDA FP32 scores", wait_minutes=0, expected_minutes=minutes),
        numerical_mode(),
    ):
        yield cuda_info()


class Snapshot:
    def __init__(self):
        self.hashes = {}

    def pin(self, path, expected=None):
        path = Path(path).resolve()
        value = sha256(path)
        if expected is not None and value != expected:
            raise ValueError(f"source/input checksum mismatch: {path}")
        if path in self.hashes and self.hashes[path] != value:
            raise ValueError(f"source/input changed between reads: {path}")
        self.hashes[path] = value
        return value

    def capture(self, path):
        raw = Path(path).read_bytes()
        self.pin(path, hashlib.sha256(raw).hexdigest())
        return raw

    def check(self):
        for path, expected in self.hashes.items():
            if sha256(path) != expected:
                raise ValueError(f"source/input changed during scoring: {path}")


def runtime_identity(info, snapshot, threads=2):
    source = Path(__file__).parent
    names = (
        "student_gpu_scores.py",
        "commands/student_gpu_scores.py",
        "student.py",
        "teacher.py",
        "text.py",
        "runs.py",
        "jobs.py",
        "gpu.py",
        "config.py",
    )
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "numpy",
            "polars",
            "pyarrow",
            "torch",
            "transformers",
            "tokenizers",
            "filelock",
        )
    }
    return {
        "sources_sha256": {name: snapshot.pin(source / name) for name in names},
        "versions": versions,
        "python": platform.python_version(),
        "gpu": info,
        "backend": BACKEND,
        "threads": threads,
        "polars_threads": pl.thread_pool_size(),
        "numerical_settings": {
            "dtype": "float32",
            "attention": "eager",
            "eval": True,
            "inference_mode": True,
            "float32_matmul_precision": "highest",
            "matmul_tf32": False,
            "cudnn_tf32": False,
            "autocast": False,
            "batch_size": BATCH_SIZE,
            "truncation": "longest_first",
            "padding": "per-query chunk",
            "max_length": 64,
        },
    }


def _policy(path, snapshot):
    path = Path(path or config.REPO_ROOT / "results/student_scoring_prospective_policy.json")
    raw = snapshot.capture(path)
    value = json.loads(raw)
    if (
        value.get("format") != "esci-student-scoring-policy-v1"
        or value["training_unchanged"].get("fit_count") != 24
        or value["training_unchanged"].get("student_source_sha256")
        != sha256(Path(student.__file__))
        or not value["authoritative_bulk_scoring"]["system_tag"].startswith(TAG)
    ):
        raise ValueError("prospective scoring policy/source/backend differs from fixed CUDA recipe")
    if not value.get("original_policies"):
        raise ValueError("scoring policy must bind original prospective selection snapshots")
    for name, expected in value["original_policies"].items():
        reference = Path(name)
        snapshot.pin(
            reference if reference.is_absolute() else config.REPO_ROOT / reference, expected
        )
    return hashlib.sha256(raw).hexdigest()


def _training(variant, seed, experiment, snapshot):
    path = student.model_dir(variant, seed, experiment=experiment) / "train_summary.json"
    captured = json.loads(snapshot.capture(path))
    summary, final = student.trained(variant, seed, experiment=experiment)
    if captured != summary or summary.get("fingerprint") != student._digest(summary["recipe"]):
        raise ValueError("completed training summary changed or recipe fingerprint mismatch")
    recipe = summary["recipe"]
    for key, expected in (("variant", variant), ("seed", seed), ("experiment", experiment)):
        if summary.get(key) != expected or recipe.get(key) != expected:
            raise ValueError(f"training artifact has another requested {key}")
    if (
        recipe.get("smoke") is not False
        or recipe.get("max_length") != 64
        or recipe.get("template") not in ("tbc", "tbcb", "tbcd")
        or recipe.get("code_sha256") != sha256(Path(student.__file__))
        or recipe.get("stop_at") != summary.get("steps")
    ):
        raise ValueError("only full completed original64 student recipes may be scored")
    for name, checksum in summary["source_final"]["files"].items():
        asset = (final / name).resolve()
        if not asset.is_relative_to(final.resolve()):
            raise ValueError("model asset escapes immutable checkpoint")
        snapshot.pin(asset, checksum)
    return summary, final


class TorchScorer:
    """HF eager FP32 forward, with the same tokenizer and query-local chunks as CPU scoring."""

    def __init__(self, path, *, device, threads=2, max_length=64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if device not in ("cpu", "cuda") or threads not in (1, 2) or max_length != 64:
            raise ValueError("canonical scorer requires cpu|cuda, at most2 threads and cap64")
        torch.set_num_threads(threads)
        self.device, self.max_length = device, max_length
        self.model = self.tokenizer = None
        self._closed = False
        initialized = False
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(path), local_files_only=True, dtype=torch.float32, attn_implementation="eager"
            )
            self.model = self.model.to(device).eval()
            self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            n = self.model.config.num_labels
            if n not in (1, 4) or (
                n == 4 and [self.model.config.id2label[i] for i in range(4)] != ["E", "S", "C", "I"]
            ):
                raise ValueError("one scalar or exact E/S/C/I classifier outputs required")
            if any(p.dtype != torch.float32 for p in self.model.parameters()):
                raise ValueError("canonical scorer refuses reduced-precision weights")
            self.score_kind = "expected_gain" if n == 4 else "raw_scalar"
            initialized = True
        finally:
            if not initialized:
                self.close()

    def close(self):
        """Offload owned model tensors and release cached VRAM before the GPU lock exits."""
        import gc

        import torch

        if self._closed:
            return
        self._closed = True
        model, self.model, self.tokenizer = self.model, None, None
        try:
            if model is not None:
                model.cpu()
        finally:
            del model
            if self.device == "cuda":
                gc.collect()
                try:
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.empty_cache()

    def score_pairs(self, queries, docs):
        import torch

        if len(queries) != len(docs) or not queries or len(queries) > BATCH_SIZE:
            raise ValueError("one nonempty query-local chunk of at most20 aligned pairs required")
        tokens = self.tokenizer(
            queries,
            docs,
            truncation="longest_first",
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        with numerical_mode(), torch.inference_mode():
            logits = self.model(**{k: v.to(self.device) for k, v in tokens.items()}).logits
            if logits.dtype != torch.float32:
                raise ValueError("canonical forward did not return FP32 logits")
            return student.ranking_scores(logits.cpu().numpy(), score_kind=self.score_kind)


def _score_group(scorer, group, budget=None):
    if not group.height or group["query_id"].n_unique() != 1 or group["query"].n_unique() != 1:
        raise ValueError("each forward group must contain exactly one query")
    scores = []
    for part in group.iter_slices(BATCH_SIZE):
        if budget is not None and budget.expired():
            raise IncompleteQuery()
        scores.append(scorer.score_pairs(part["query"].to_list(), part["doc"].to_list()))
    return np.concatenate(scores)


def _cache(path, contract, groups):
    path = Path(path)
    manifest = path / "manifest.json"
    proof = {
        "format": "esci-student-cuda-cache-v1",
        "contract": contract,
        "identity": _digest(contract),
    }
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != proof:
            raise ValueError("CUDA cache identity/backend/source/runtime contract mismatch")
    elif path.exists() and any(path.iterdir()):
        raise ValueError("CUDA cache has untracked files without immutable manifest")
    else:
        _write(manifest, proof)
    allowed = {"manifest.json"}
    for i in range(len(groups)):
        allowed.update(
            f"q{i:06d}{suffix}" for suffix in (".json", ".parquet", ".json.part", ".parquet.part")
        )
    if any(p.name not in allowed for p in path.iterdir()):
        raise ValueError("CUDA query cache contains an unexpected/hidden query record")
    return {"backend": contract["backend"], "identity": proof["identity"]}


def _model_record(summary):
    return {
        "variant": summary["variant"],
        "seed": summary["seed"],
        "experiment": summary["experiment"],
        "training_fingerprint": summary["fingerprint"],
        "source_final": summary["source_final"],
        "template": summary["recipe"]["template"],
        "max_length": summary["recipe"]["max_length"],
        "score_kind": "expected_gain" if summary["recipe"]["loss"] == "class-ce" else "raw_scalar",
    }


def _pin_inputs(split, hashes, snapshot):
    for name, path in _input_paths(split).items():
        snapshot.pin(path, hashes[name])
    snapshot.pin(config.prepared_dir() / "us_products.parquet")


def _selected_groups(frame, n_queries):
    groups = frame.partition_by("query_id", maintain_order=True)
    if type(n_queries) is not int or not 64 <= n_queries <= len(groups):
        raise ValueError("parity requires at least64 complete dev queries within the population")
    chosen = sorted(
        np.random.default_rng(0).choice(len(groups), size=n_queries, replace=False).tolist()
    )
    return [groups[i] for i in chosen]


def parity(
    variant, seed, *, experiment="", out, n_queries=64, max_minutes=8, threads=2, policy_path=None
):
    """Artifacts-only numerical gate; no relevance metrics or canonical score runs."""
    budget = _budget(max_minutes)
    if threads not in (1, 2):
        raise ValueError("at most2 threads required")
    _threads(threads)
    snapshot = Snapshot()
    with gpu_session(max_minutes) as info, ExitStack() as resources:
        runtime = runtime_identity(info, snapshot, threads)
        policy = _policy(policy_path, snapshot)
        summary, final = _training(variant, seed, experiment, snapshot)
        model_record = _model_record(summary)
        frame, inputs = load_inputs("dev", model_record["template"])
        _pin_inputs("dev", inputs, snapshot)
        groups = _selected_groups(frame, n_queries)
        contract = {
            "backend": BACKEND,
            "runtime_identity": runtime,
            "policy_sha256": policy,
            "model": model_record,
            "inputs": inputs,
            "n_queries": n_queries,
            "selection": "uniform complete dev queries, numpy.default_rng(0), sorted indices",
        }
        if Path(out).resolve() in snapshot.hashes:
            raise ValueError("parity output cannot replace a source/model/data input")
        directory = config.artifacts_dir() / "student/cuda_parity" / _digest(contract)[:24]
        cpu = cuda = None
        records, complete = [], True
        for device in ("cpu", "cuda"):
            _cache(directory / device, {**contract, "backend": f"torch-{device}-fp32"}, groups)
        for i, group in enumerate(groups):
            if budget.expired():
                complete = False
                break
            values = {}
            for device in ("cpu", "cuda"):

                def compute(device=device, group=group):
                    nonlocal cpu, cuda
                    if (cpu if device == "cpu" else cuda) is None:
                        loaded = TorchScorer(final, device=device, threads=threads, max_length=64)
                        resources.callback(loaded.close)
                        snapshot.check()  # close source/hash -> model-load gap before any cache write
                        if loaded.score_kind != model_record["score_kind"]:
                            raise ValueError("classifier/recorded training score kind mismatch")
                        if device == "cpu":
                            cpu = loaded
                        else:
                            cuda = loaded
                    return _score_group(cpu if device == "cpu" else cuda, group, budget=budget)

                if budget.expired():
                    complete = False
                    break
                try:
                    values[device] = cached_query(
                        directory / device / f"q{i:06d}",
                        {"identity": _digest(contract), "backend": f"torch-{device}-fp32"},
                        group,
                        compute,
                    )
                except IncompleteQuery:
                    complete = False
                    break
            if not complete:
                break
            records.append(
                {
                    "query_id": group["query_id"][0],
                    "product_ids": group["product_id"].to_list(),
                    "cpu_scores": values["cpu"].tolist(),
                    "cuda_scores": values["cuda"].tolist(),
                }
            )
        snapshot.check()  # required on PARTIAL as well as complete results
        report = {
            "format": "esci-student-cuda-parity-v1",
            "status": "complete" if complete else "partial",
            "contract": contract,
            "records": records,
            "comparison": parity_summary(records),
            "test_labels_read": False,
            "relevance_metrics_computed": False,
        }
        if Path(out).exists():
            old = json.loads(Path(out).read_bytes())
            if old.get("contract") != contract:
                raise ValueError("existing parity report has another immutable contract")
        _write(out, report)
        return complete


def _require_parity(path, runtime, policy, score_kind, snapshot):
    raw = snapshot.capture(path)
    report = json.loads(raw)
    c = report["contract"]
    if (
        report.get("format") != "esci-student-cuda-parity-v1"
        or report.get("status") != "complete"
        or c.get("runtime_identity") != runtime
        or c.get("policy_sha256") != policy
        or c.get("backend") != BACKEND
        or c["model"].get("score_kind") != score_kind
    ):
        raise ValueError("parity evidence backend/source/runtime/policy/score-kind mismatch")
    comparison = parity_summary(report["records"])
    if comparison != report["comparison"] or not comparison["pass"] or comparison["n_queries"] < 64:
        raise ValueError("fixed numeric parity gate failed or insufficient complete queries")
    model = c["model"]
    expected_exp = (
        "original-hybrid-class-ce" if score_kind == "expected_gain" else "original-hybrid-aug"
    )
    if (
        model["variant"] != "label"
        or model["experiment"] != expected_exp
        or (score_kind == "raw_scalar" and model["seed"] != 1)
    ):
        raise ValueError("parity must use the prospectively specified actual completed label arm")
    summary, _ = _training(model["variant"], model["seed"], model["experiment"], snapshot)
    if _model_record(summary) != model:
        raise ValueError("parity checkpoint provenance changed")
    frame, inputs = load_inputs("dev", model["template"])
    _pin_inputs("dev", inputs, snapshot)
    if inputs != c["inputs"]:
        raise ValueError("parity dev input snapshot changed")
    groups = _selected_groups(frame, c["n_queries"])
    if [(g["query_id"][0], g["product_id"].to_list()) for g in groups] != [
        (r["query_id"], r["product_ids"]) for r in report["records"]
    ]:
        raise ValueError("parity has omitted/partial/wrong-order dev queries")
    directory = config.artifacts_dir() / "student/cuda_parity" / _digest(c)[:24]
    for device in ("cpu", "cuda"):
        device_contract = {**c, "backend": f"torch-{device}-fp32"}
        expected_manifest = {
            "format": "esci-student-cuda-cache-v1",
            "contract": device_contract,
            "identity": _digest(device_contract),
        }
        if json.loads(snapshot.capture(directory / device / "manifest.json")) != expected_manifest:
            raise ValueError("parity device cache manifest/contract mismatch")
        for i, (group, row) in enumerate(zip(groups, report["records"], strict=True)):
            values = _read_cached_query(
                directory / device / f"q{i:06d}",
                {"identity": _digest(c), "backend": f"torch-{device}-fp32"},
                group,
                snapshot,
            )
            if not np.array_equal(values, np.asarray(row[f"{device}_scores"], dtype=np.float64)):
                raise ValueError(
                    "parity report scores differ from checked immutable device-cache proof"
                )
    return hashlib.sha256(raw).hexdigest()


def _validate_output(frame, pairs):
    keys = ["query_id", "product_id"]
    if (
        frame.columns != [*keys, "score"]
        or not frame.select(keys).equals(pairs.select(keys))
        or not frame["score"].is_finite().all()
        or frame["score"].null_count()
    ):
        raise ValueError("run must have finite scores and exact ordered A candidate coverage")


def _existing(split, system, meta, pairs, snapshot=None):
    path = runs.run_path("A", split, system)
    sidecar = path.with_suffix(".json")
    pending = path.with_suffix(".json.pending")
    if not path.exists() and not sidecar.exists():
        if pending.exists() and any(
            json.loads(pending.read_bytes()).get(k) != v for k, v in meta.items()
        ):
            raise ValueError("existing pending publication has different provenance")
        return False
    recovering = path.exists() and not sidecar.exists() and pending.exists()
    if recovering:
        sidecar = pending
    if not path.exists() or not sidecar.exists():
        raise ValueError(
            "existing canonical run/sidecar is incomplete; publication refuses overwrite"
        )
    saved_meta = json.loads(sidecar.read_bytes())
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != saved_meta.get("sha256") or any(
        saved_meta.get(k) != v for k, v in meta.items()
    ):
        raise ValueError(
            "existing canonical run has different provenance/checksum; refuses overwrite"
        )
    _validate_output(pl.read_parquet(io.BytesIO(raw)), pairs)
    if recovering:
        _write(path.with_suffix(".json"), saved_meta)
        if snapshot is not None and pending.resolve() in snapshot.hashes:
            snapshot.pin(path.with_suffix(".json"), snapshot.hashes[pending.resolve()])
            del snapshot.hashes[pending.resolve()]
        pending.unlink()
    return True


def _counterpart(split, system, meta, snapshot):
    """Separate budgeted split calls must retain exactly the same stable score provenance."""
    other = "test" if split == "dev" else "dev"
    path = runs.run_path("A", other, system)
    sidecar = path.with_suffix(".json")
    if not path.exists() and not sidecar.exists():
        return
    if path.exists() and not sidecar.exists() and path.with_suffix(".json.pending").exists():
        sidecar = path.with_suffix(".json.pending")
    if not path.exists() or not sidecar.exists():
        raise ValueError("published counterpart run/sidecar is incomplete")
    saved = json.loads(snapshot.capture(sidecar))
    stable = {
        k: v
        for k, v in saved.get("config", {}).items()
        if k not in ("score_identity", "score_inputs")
    }
    expected = {
        k: v for k, v in meta["config"].items() if k not in ("score_identity", "score_inputs")
    }
    if (
        stable != expected
        or saved.get("model_ids") != meta["model_ids"]
        or saved.get("seed") != meta["seed"]
        or saved.get("system") != system
        or saved.get("split") != other
        or saved.get("protocol") != "A"
    ):
        raise ValueError("dev/test counterpart lacks matching stable scoring/model provenance")
    snapshot.pin(path, saved["sha256"])


def _publish(frame, pairs, split, system, meta, snapshot):
    """Same A run schema; direct projected validator avoids legacy dev label materialization."""
    _validate_output(frame, pairs)
    snapshot.check()
    if _existing(split, system, meta, pairs, snapshot):
        return
    path = runs.run_path("A", split, system)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    frame.write_parquet(temporary, compression="zstd")
    sidecar = {
        **meta,
        "sha256": sha256(temporary),
        "git_head": runs._git_head(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": "agent-written",
    }
    pending = path.with_suffix(".json.pending")
    _write(pending, sidecar)
    snapshot.check()
    os.replace(temporary, path)
    _write(path.with_suffix(".json"), sidecar)
    pending.unlink()


def score(
    variant,
    seed,
    *,
    experiment="",
    splits=("dev", "test"),
    parity_path,
    policy_path=None,
    max_minutes=8,
    threads=2,
):
    """Full canonical CUDA score runs, only after fixed numeric parity evidence passes."""
    from filelock import FileLock

    budget = _budget(max_minutes)
    if (
        not splits
        or len(splits) != len(set(splits))
        or any(s not in ("dev", "test") for s in splits)
    ):
        raise ValueError("score requires distinct dev/test splits; train scoring is forbidden")
    if threads not in (1, 2):
        raise ValueError("at most2 threads required")
    _threads(threads)
    system = student.score_system_name(variant, seed, experiment=experiment, score_tag=TAG)
    lock = config.artifacts_dir() / "student/cuda_scores" / f"{system}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    snapshot, scorer = Snapshot(), None
    with FileLock(str(lock), timeout=0), gpu_session(max_minutes) as info, ExitStack() as resources:
        runtime = runtime_identity(info, snapshot, threads)
        policy = _policy(policy_path, snapshot)
        summary, final = _training(variant, seed, experiment, snapshot)
        model = _model_record(summary)
        parity_sha = _require_parity(parity_path, runtime, policy, model["score_kind"], snapshot)
        shared = {
            "training": summary["recipe"],
            "backend": BACKEND,
            "runtime_identity": runtime,
            "scoring_closure_sha256": _digest(runtime),
            "policy_sha256": policy,
            "parity_sha256": parity_sha,
            "batch_size": BATCH_SIZE,
            "threads": threads,
            "template": model["template"],
            "max_length": 64,
            "quantized": False,
            "batching": "one query at a time, product_id order",
            "score_kind": model["score_kind"],
        }
        for split in splits:
            if budget.expired():
                snapshot.check()
                return False
            frame, inputs = load_inputs(split, model["template"])
            _pin_inputs(split, inputs, snapshot)
            contract = {
                **shared,
                "model": model,
                "inputs": inputs,
                "pairs_sha256": teacher.pairs_sha256(frame),
                "texts_sha256": teacher.texts_sha256(frame["query"], frame["doc"]),
            }
            identity = _digest(contract)
            meta = {
                "system": system,
                "protocol": "A",
                "split": split,
                "rung": "L7",
                "seed": seed,
                "n_rows": frame.height,
                "n_queries": frame["query_id"].n_unique(),
                "description": f"{variant} original student, eager CUDA FP32, {model['template']}/64",
                "config": {**shared, "score_identity": identity, "score_inputs": inputs},
                "model_ids": {
                    "checkpoint_sha256": summary["source_final"]["sha256"],
                    "training_fingerprint": summary["fingerprint"],
                },
            }
            snapshot.check()
            _counterpart(split, system, meta, snapshot)
            if _existing(split, system, meta, frame, snapshot):
                continue
            groups = frame.partition_by("query_id", maintain_order=True)
            directory = (
                config.artifacts_dir() / "student/cuda_scores" / system / f"{split}-{identity[:16]}"
            )
            query_contract = _cache(directory, contract, groups)
            scores = []
            for i, group in enumerate(groups):
                if budget.expired():
                    snapshot.check()
                    return False

                def compute(group=group):
                    nonlocal scorer
                    if scorer is None:
                        scorer = TorchScorer(final, device="cuda", threads=threads, max_length=64)
                        resources.callback(scorer.close)
                        snapshot.check()
                        if scorer.score_kind != model["score_kind"]:
                            raise ValueError("classifier/recorded training score kind mismatch")
                    return _score_group(scorer, group, budget=budget)

                try:
                    scores.append(
                        cached_query(directory / f"q{i:06d}", query_contract, group, compute)
                    )
                except IncompleteQuery:
                    snapshot.check()
                    return False
            output = frame.select("query_id", "product_id").with_columns(
                pl.Series("score", np.concatenate(scores), dtype=pl.Float64)
            )
            _publish(output, frame, split, system, meta, snapshot)
        snapshot.check()
        return True
