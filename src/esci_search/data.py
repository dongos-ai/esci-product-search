"""Download the official ESCI files, verify them, and build the US Task-1 tables.

Agent-scaffolded plumbing (see README, "Provenance"). Read it before you run it, and check every
expected count below against the ESCI README table yourself.

Downloads are untrusted data. They go to raw_dir(), outside the repo, and are only ever read as
data. Run this module through the installed console script (`uv run esci data ...`).
"""

from __future__ import annotations

import hashlib
import json
import time
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from esci_search import config

_REPO = "amazon-science/esci-data"
_DIR = "shopping_queries_dataset"


@dataclass(frozen=True)
class RemoteFile:
    name: str
    size: int  # bytes, from the GitHub contents API (checked 2026-10-27)
    lfs: bool  # Git LFS object: raw.githubusercontent.com serves only a ~133-byte pointer

    def urls(self) -> list[str]:
        if self.lfs:
            return [
                f"https://media.githubusercontent.com/media/{_REPO}/main/{_DIR}/{self.name}",
                f"https://github.com/{_REPO}/raw/main/{_DIR}/{self.name}",
            ]
        return [f"https://raw.githubusercontent.com/{_REPO}/main/{_DIR}/{self.name}"]


EXAMPLES = RemoteFile("shopping_queries_dataset_examples.parquet", 51_286_808, lfs=True)
PRODUCTS = RemoteFile("shopping_queries_dataset_products.parquet", 1_108_857_465, lfs=True)
SOURCES = RemoteFile("shopping_queries_dataset_sources.csv", 1_682_802, lfs=False)
FILES = (EXAMPLES, PRODUCTS, SOURCES)

# Judgment and query counts come from the ESCI README table (the paper's numbers differ
# slightly; cite the README). Product counts come from summing the HF mirror's product splits.
EXPECTED = {
    "examples_rows": 2_621_288,
    "small_rows": 1_118_011,
    "small_train_rows": 781_638,
    "small_test_rows": 336_373,
    "us_small_rows": 601_354,
    "us_small_train_rows": 419_653,
    "us_small_test_rows": 181_701,
    "us_small_train_queries": 20_888,
    "us_small_test_queries": 8_956,
    "products_rows": 1_814_924,
    "us_products_rows": 1_215_854,
}

DEV_PERCENT = 20


# ---------------------------------------------------------------------------------- download


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _looks_like_lfs_pointer(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(64).startswith(b"version https://git-lfs")


def _is_parquet(path: Path) -> bool:
    if path.stat().st_size < 8:
        return False
    with open(path, "rb") as f:
        head = f.read(4)
        f.seek(-4, 2)
        tail = f.read(4)
    return head == b"PAR1" and tail == b"PAR1"


def _problem(f: RemoteFile, path: Path) -> str | None:
    """None if path holds the real file, else what is wrong with it."""
    if not path.exists():
        return "missing"
    size = path.stat().st_size
    if _looks_like_lfs_pointer(path):
        return f"Git LFS pointer ({size} bytes), not the data"
    if size != f.size:
        return f"size {size:,} bytes, expected {f.size:,}"
    if f.name.endswith(".parquet") and not _is_parquet(path):
        return "no PAR1 magic bytes"
    return None


def _fetch(url: str, dest: Path) -> str:
    """Stream url into dest through a .part file. Returns the final URL after redirects."""
    tmp = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "esci-search (portfolio project)"})
    with urllib.request.urlopen(request, timeout=120) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, last = 0, time.monotonic()
        while block := resp.read(1 << 20):
            out.write(block)
            done += len(block)
            if time.monotonic() - last > 10:
                print(f"  {done / 1e6:,.0f} of {total / 1e6:,.0f} MB", flush=True)
                last = time.monotonic()
        final_url = resp.geturl()
    tmp.replace(dest)
    return final_url


def download(force: bool = False) -> dict:
    """Fetch the three official files into raw_dir() and record url, size and sha256."""
    raw = config.raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for f in FILES:
        path = raw / f.name
        if not force and _problem(f, path) is None:
            print(f"ok      {f.name} (already present)")
            continue
        for url in f.urls():
            print(f"fetch   {f.name} ({f.size / 1e6:,.1f} MB) from {url}", flush=True)
            try:
                final_url = _fetch(url, path)
            except OSError as e:
                print(f"  failed: {e}")
                continue
            problem = _problem(f, path)
            if problem is None:
                break
            print(f"  rejected: {problem}")
        else:
            raise RuntimeError(f"no valid copy of {f.name}; see the messages above")

        manifest[f.name] = {
            "url": url,
            "final_url": final_url,
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
            "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"ok      {f.name} sha256 {manifest[f.name]['sha256'][:16]}...")
    return manifest


# ------------------------------------------------------------------------------------ verify


def verify_files() -> list[str]:
    """Sizes, magic bytes, and sha256 against the manifest written at download time."""
    raw = config.raw_dir()
    manifest_path = raw / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    problems = []
    for f in FILES:
        path = raw / f.name
        problem = _problem(f, path)
        if problem:
            problems.append(f"{f.name}: {problem}")
            continue
        recorded = manifest.get(f.name, {}).get("sha256")
        if recorded is None:
            problems.append(f"{f.name}: not in manifest.json (re-run download)")
        elif recorded != _sha256(path):
            problems.append(f"{f.name}: sha256 differs from manifest.json")
    return problems


def count_table() -> dict[str, int]:
    """The counts the ESCI README publishes, recomputed from the raw files."""
    import polars as pl

    raw = config.raw_dir()
    examples = pl.scan_parquet(raw / EXAMPLES.name)
    products = pl.scan_parquet(raw / PRODUCTS.name)

    groups = (
        examples.group_by("small_version", "product_locale", "split")
        .agg(rows=pl.len(), queries=pl.col("query_id").n_unique())
        .collect()
    )
    small = groups.filter(pl.col("small_version") == 1)
    us = small.filter(pl.col("product_locale") == "us")

    def total(df: pl.DataFrame, column: str = "rows", split: str | None = None) -> int:
        if split is not None:
            df = df.filter(pl.col("split") == split)
        return int(df[column].sum())

    us_products = products.filter(pl.col("product_locale") == "us")
    return {
        "examples_rows": total(groups),
        "small_rows": total(small),
        "small_train_rows": total(small, split="train"),
        "small_test_rows": total(small, split="test"),
        "us_small_rows": total(us),
        "us_small_train_rows": total(us, split="train"),
        "us_small_test_rows": total(us, split="test"),
        "us_small_train_queries": total(us, "queries", "train"),
        "us_small_test_queries": total(us, "queries", "test"),
        "products_rows": int(products.select(pl.len()).collect().item()),
        "us_products_rows": int(us_products.select(pl.len()).collect().item()),
    }


def integrity() -> dict[str, int]:
    """Problems that would silently corrupt joins or splits. Each should be 0."""
    import polars as pl

    raw = config.raw_dir()
    examples = pl.scan_parquet(raw / EXAMPLES.name)
    keys = pl.scan_parquet(raw / PRODUCTS.name).select("product_locale", "product_id")
    us_small = examples.filter((pl.col("small_version") == 1) & (pl.col("product_locale") == "us"))

    def count(frame: pl.LazyFrame) -> int:
        return int(frame.select(pl.len()).collect().item())

    return {
        "us_small_rows_without_product": count(
            us_small.join(keys, on=["product_locale", "product_id"], how="anti")
        ),
        "duplicate_product_keys": count(
            keys.group_by("product_locale", "product_id").len().filter(pl.col("len") > 1)
        ),
        "query_ids_in_both_splits": count(
            us_small.group_by("query_id").agg(pl.col("split").n_unique().alias("n")).filter(pl.col("n") > 1)
        ),
    }


def verify() -> bool:
    """Print a file report, the README count table and the integrity checks. True if all pass."""
    problems = verify_files()
    for p in problems:
        print(f"FILE  {p}")
    if problems:
        return False

    ok = True
    got = count_table()
    print(f"{'count':30} {'expected':>12} {'got':>12}")
    for key, want in EXPECTED.items():
        have = got[key]
        ok &= have == want
        print(f"{key:30} {want:>12,} {have:>12,}  {'ok' if have == want else 'MISMATCH'}")
    for key, value in integrity().items():
        ok &= value == 0
        print(f"{key:30} {0:>12,} {value:>12,}  {'ok' if value == 0 else 'CHECK'}")
    return ok


# ----------------------------------------------------------------------------------- prepare


def normalize_query(query: str) -> str:
    """Unicode NFKC, lowercase, single spaces.

    This decides which queries count as "the same" for the dev carve and the overlap audit.
    You own this choice: change it and you change both.
    """
    return " ".join(unicodedata.normalize("NFKC", query).lower().split())


def dev_bucket(normalized_query: str, salt: str = "esci-dev-v1") -> int:
    """Deterministic 0-99 bucket per normalized query, so identical strings share a split."""
    digest = hashlib.sha256(f"{salt}\x00{normalized_query}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100


def prepare() -> dict:
    """Build the US Task-1 tables and move the test labels into the sealed directory.

    prepared/us_train_dev.parquet       train queries with labels; role = train | dev
    prepared/us_test_candidates.parquet test query-product pairs, NO labels
    prepared/us_products.parquet        the 1.2M US products
    sealed/us_test_qrels.parquet        test labels; read only via sealing.open_test_qrels

    `source` is ESCI's query-sampling strategy (negations, parse_pattern, ...). Use it for
    slicing results only. It is not a model feature: production traffic has no such column.
    """
    import polars as pl

    raw, out, sealed = config.raw_dir(), config.prepared_dir(), config.sealed_dir()
    out.mkdir(parents=True, exist_ok=True)
    sealed.mkdir(parents=True, exist_ok=True)

    sources = pl.read_csv(raw / SOURCES.name).select("query_id", "source")
    rows = (
        pl.scan_parquet(raw / EXAMPLES.name)
        .filter((pl.col("small_version") == 1) & (pl.col("product_locale") == "us"))
        .select("query_id", "query", "product_id", "esci_label", "split")
        .collect()
        .with_columns(
            pl.col("query").map_elements(normalize_query, return_dtype=pl.String).alias("query_norm")
        )
        .join(sources, on="query_id", how="left")
    )

    train = (
        rows.filter(pl.col("split") == "train")
        .with_columns(
            pl.when(pl.col("query_norm").map_elements(dev_bucket, return_dtype=pl.Int64) < DEV_PERCENT)
            .then(pl.lit("dev"))
            .otherwise(pl.lit("train"))
            .alias("role")
        )
        .drop("split")
    )
    test = rows.filter(pl.col("split") == "test").drop("split")

    train.write_parquet(out / "us_train_dev.parquet")
    test.drop("esci_label").write_parquet(out / "us_test_candidates.parquet")
    test.select("query_id", "product_id", "esci_label").write_parquet(sealed / "us_test_qrels.parquet")

    products = (
        pl.scan_parquet(raw / PRODUCTS.name)
        .filter(pl.col("product_locale") == "us")
        .drop("product_locale")
        .collect()
    )
    products.write_parquet(out / "us_products.parquet")

    def describe(df: pl.DataFrame) -> dict[str, int]:
        return {"queries": df["query_id"].n_unique(), "rows": df.height}

    summary = {
        "train": describe(train.filter(pl.col("role") == "train")),
        "dev": describe(train.filter(pl.col("role") == "dev")),
        "test": describe(test),
        "us_products": products.height,
        "queries_missing_source": int(rows.filter(pl.col("source").is_null())["query_id"].n_unique()),
        "dev_percent_target": DEV_PERCENT,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
