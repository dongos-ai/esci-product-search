"""Write label-free L0 scores: the tie-aware evaluator integrates random permutations exactly."""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from esci_search import config, runs


def main():
    for split in ("dev", "test"):
        source = config.prepared_dir() / (
            "us_test_candidates.parquet" if split == "test" else "us_train_dev.parquet"
        )
        pairs = runs.candidates(split).select("query_id", "product_id")
        path = runs.write_run(
            pairs.with_columns(pl.lit(0.0).alias("score")),
            protocol="A",
            split=split,
            system="L0-expected-random",
            meta={
                "rung": "L0",
                "source_sha256": runs._sha256(source),
                "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "method": "all scores tied; exact evaluator expectation over random candidate permutations, not one Monte Carlo draw",
                "labels_used_for_scores": False,
            },
        )
        print(f"{split}: {pairs.height:,} label-free scores; {path}", flush=True)


if __name__ == "__main__":
    main()
