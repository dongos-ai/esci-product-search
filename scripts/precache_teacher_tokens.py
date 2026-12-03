"""CPU-only token preparation; test inputs contain no relevance labels."""

from __future__ import annotations

import json
import time

from esci_search import config, teacher


def main():
    _, final, _ = teacher.trained("full")
    tokenizer = teacher.load_tokenizer(final)
    records = {}
    for split in ("dev", "test"):
        start = time.perf_counter()
        frame = teacher.split_pairs(split)
        enc = teacher.encoded_split(split, frame, tokenizer, teacher.MAX_LEN)
        records[split] = {
            "n_pairs": len(enc),
            "n_queries": frame["query_id"].n_unique(),
            "max_length": teacher.MAX_LEN,
            "fraction_truncated": float((enc.full_len > teacher.MAX_LEN).mean()),
            "tokenizer_sha256": teacher.tokenizer_fingerprint(tokenizer),
            "texts_sha256": teacher.texts_sha256(frame["query"], frame["doc"]),
            "seconds_including_input_hydration": time.perf_counter() - start,
            "test_labels_read": False,
        }
        print(json.dumps({split: records[split]}), flush=True)
    target = config.results_dir() / "completion" / "teacher-token-preparation.json"
    target.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
