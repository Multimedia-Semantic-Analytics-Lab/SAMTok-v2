# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Index an SFT JSONL for packed training: writes ``<jsonl>.index.npz`` with each record's byte offset and
token length (chat-templated text plus visual tokens at the training image budget).

Image sizes come from the record's ``image_sizes`` when present, otherwise from the images themselves.

    python jobs/data/measure_lengths.py --data train.jsonl --processor <hf checkpoint> \
        --image-tfrecord-glob '<images>/*.tfrecord' --workers 32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from datalib.sft_data import MAX_IMAGE_TOKENS, measure  # noqa: E402

_state = {}


def _init(processor_path: str, globs: list[str], image_folder: str, max_image_tokens: int) -> None:
    from transformers import AutoProcessor

    from datalib.image_pool import KeyedImagePool

    _state.update(processor=AutoProcessor.from_pretrained(processor_path), pool=KeyedImagePool(globs, image_folder),
                  max_image_tokens=max_image_tokens)


def _lengths(args: tuple[str, int, int]) -> np.ndarray:
    path, start, count = args
    out = np.zeros(count, dtype=np.int32)
    with open(path, "rb") as f:
        f.seek(start)
        i = 0
        while i < count:
            line = f.readline()
            if not line.strip():
                continue
            record = json.loads(line)
            sizes = record.get("image_sizes") or [_state["pool"].load(ref).size for ref in record.get("images", [])]
            out[i] = measure(record, _state["processor"], sizes, _state["max_image_tokens"])
            i += 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--processor", required=True, help="HF checkpoint whose processor and chat template are used")
    parser.add_argument("--image-tfrecord-glob", action="append", default=[])
    parser.add_argument("--image-folder", default=None)
    parser.add_argument("--max-image-tokens", type=int, default=MAX_IMAGE_TOKENS)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    offsets, pos = [], 0
    with open(args.data, "rb") as f:
        for line in f:
            if line.strip():
                offsets.append(pos)
            pos += len(line)
    offsets = np.array(offsets, dtype=np.int64)
    chunk = 2000
    jobs = [(args.data, int(offsets[i]), min(chunk, len(offsets) - i)) for i in range(0, len(offsets), chunk)]
    with Pool(args.workers, _init, (args.processor, args.image_tfrecord_glob, args.image_folder, args.max_image_tokens)) as pool:
        lengths = np.concatenate(pool.map(_lengths, jobs)) if jobs else np.zeros(0, dtype=np.int32)
    np.savez(args.data + ".index.npz", offsets=offsets, lengths=lengths)
    print(f"{len(offsets)} records, tokens per record: mean {lengths.mean():.0f}, max {lengths.max()} -> {args.data}.index.npz")


if __name__ == "__main__":
    main()
