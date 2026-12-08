# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Warm the optional local byte cache from keyed TFRecords (tfd-utils) without rewriting records."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", default=os.environ.get("TRAIN_FILE"))
    parser.add_argument("--test-file", default=os.environ.get("TEST_FILE"))
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not args.train_file or not os.environ.get("SAMTOK_LOCAL_IMAGE_CACHE"):
        parser.error("Set TRAIN_FILE and SAMTOK_LOCAL_IMAGE_CACHE (plus MOPD_IMAGE_GLOBS)")

    import numpy as np
    import pandas as pd

    from datalib.mopd_images import open_cached_keyed_image

    train = pd.read_parquet(args.train_file)
    if 0 < args.max_samples < len(train):
        # Same random subset selection as verl's RLHFDataset with data.seed set.
        train = train.iloc[np.random.default_rng(args.seed).choice(len(train), args.max_samples, replace=False)]
    rows = train.to_dict("records")
    if args.test_file:
        rows += pd.read_parquet(args.test_file).to_dict("records")
    keys = sorted({image["image"] for row in rows for image in row["images"]})
    if any(not key.startswith("samtok-key://") for key in keys):
        raise ValueError("This warmer expects a parquet with samtok-key:// image URIs")

    def warm(key: str) -> list[int]:
        with open_cached_keyed_image(key) as image:
            return list(image.size)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(warm, key): key for key in keys}
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            if n % 25 == 0 or n == len(keys):
                print(f"Cached {n}/{len(keys)} images", flush=True)

    report = {
        "seed": args.seed,
        "train_rows": len(train),
        "unique_images": len(keys),
        "domain_counts": dict(Counter(train.data_source)),
        "image_bytes_unchanged": True,
    }
    (Path(os.environ["SAMTOK_LOCAL_IMAGE_CACHE"]) / "warmup.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
