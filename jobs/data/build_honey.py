# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Package Honey-Data-1M (https://huggingface.co/datasets/Open-Bee/Honey-Data-1M) for SFT: a keyed image TFRecord
pool plus conversation JSONL (docs/conventions.md).

* Kept rows: exactly one image and exactly one ``<image>`` marker.
* The leading ``<think>...</think>`` block of every assistant turn is removed (the chat template adds the think
  block); rows whose answer then has fewer than 8 characters are dropped (the answer was inside the block).
* Images above 30 MP are downsized to a long side of 3,000 pixels (JPEG quality 92); others keep their bytes.
* Image key: ``honey1m_<parquet shard:05d>_<kept row:06d>``.

    python jobs/data/build_honey.py --parquet '<Honey-Data-1M>/honey_data_1m/train-*.parquet' --out <dir> --workers 32

Writes ``<out>/images/<shard>_of_<n>.tfrecord`` (+ its index) and ``<out>/parts/<shard>.jsonl``; concatenate
the parts for training. Finished shards are skipped on rerun.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

THINK_RE = re.compile(r"<think>\n(.*?)</think>\n*", re.S)
MIN_ANSWER_CHARS = 8
GIANT_PIXELS = 30_000_000
GIANT_LONG_SIDE = 3000
ROLES = {"human": "user", "gpt": "assistant"}


def shrink(raw: bytes) -> tuple[bytes, list[int]]:
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        scale = GIANT_LONG_SIDE / max(w, h)
        small = im.convert("RGB").resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        small.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), list(small.size)


def convert(row: dict) -> list[dict] | None:
    """Honey conversation -> messages, or None when the row is dropped."""
    conv = row["conversations"]
    if len(row["images"] or []) != 1 or sum(c["value"].count("<image>") for c in conv) != 1:
        return None
    messages = []
    for c in conv:
        text = c["value"]
        if c["from"] == "gpt":
            m = THINK_RE.match(text)
            if m:
                text = text[m.end():]
            if len(text.strip()) < MIN_ANSWER_CHARS:
                return None
        messages.append({"role": ROLES.get(c["from"], c["from"]), "content": text})
    return messages


def build_shard(job: tuple[str, int, int, str]) -> tuple[int, int]:
    import pyarrow.parquet as pq
    from tfd_utils.pb2 import BytesList, Example, Feature, Features
    from tfd_utils.writer.tf_writer import TFRecordWriter

    path, i, n, out = job
    tfrecord = f"{out}/images/{i:05d}_of_{n:05d}.tfrecord"
    part = f"{out}/parts/{i:05d}.jsonl"
    if os.path.exists(part):
        return i, sum(1 for _ in open(part))
    kept = 0
    with TFRecordWriter(tfrecord + ".tmp") as writer, open(part + ".tmp", "w") as f:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                messages = convert(row)
                if messages is None:
                    continue
                raw = row["images"][0]["bytes"]
                size = list((row.get("img_size") or [[0, 0]])[0])
                try:
                    if size[0] * size[1] > GIANT_PIXELS:
                        raw, size = shrink(raw)
                    elif not size[0]:
                        size = list(Image.open(io.BytesIO(raw)).size)
                except Exception:  # noqa: BLE001 - undecodable image
                    continue
                key = f"honey1m_{i:05d}_{kept:06d}"
                writer.write(Example(features=Features(feature={
                    "key": Feature(bytes_list=BytesList(value=[key.encode()])),
                    "jpg": Feature(bytes_list=BytesList(value=[raw])),
                })).SerializeToString())
                f.write(json.dumps({"messages": messages, "images": [key], "image_sizes": [size]}, ensure_ascii=False) + "\n")
                kept += 1
    os.replace(tfrecord + ".tmp", tfrecord)
    os.replace(part + ".tmp", part)
    return i, kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", required=True, help="glob of the Honey-Data-1M parquet shards")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    files = sorted(glob.glob(args.parquet))
    os.makedirs(f"{args.out}/images", exist_ok=True)
    os.makedirs(f"{args.out}/parts", exist_ok=True)
    # Shard numbers come from the file names (train-<i>-of-<n>.parquet), so a subset keeps its keys.
    jobs = []
    for path in files:
        m = re.search(r"(\d+)-of-(\d+)", os.path.basename(path))
        i, n = (int(m.group(1)), int(m.group(2))) if m else (len(jobs), len(files))
        jobs.append((path, i, n, args.out))
    total = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, kept in pool.map(build_shard, jobs):
            total += kept
            print(f"shard {i:05d}: {kept} rows (total {total})", flush=True)

    from datalib.tfrecords import open_tfrecords

    open_tfrecords(f"{args.out}/images/*.tfrecord").index  # build and save the pool index
    print(f"{total} rows; images -> {args.out}/images, conversations -> {args.out}/parts")


if __name__ == "__main__":
    main()
