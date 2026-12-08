# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Packed SFT data: JSONL conversations, binned into packs of at most ``max_length`` tokens.

A record is ``{"messages": [{"role", "content"}, ...], "images": [ref, ...]}`` with ``<image>`` markers in the
message text; an image ref is a key of the keyed image TFRecords or a file path. Optional
``"image_sizes": [[width, height], ...]`` lets the token length be computed without reading the images.

Lengths are measured once (``jobs/data/measure_lengths.py``) into ``<jsonl>.index.npz`` (byte offsets and
token lengths). Records longer than ``max_length`` are dropped, the rest are binned first-fit-decreasing in
chunks of 1,000 records, and each dataset item is one pack. Pack order is reshuffled every epoch.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Optional, Sequence

import numpy as np
import torch
from PIL import Image

IMAGE_FACTOR = 32  # Qwen3.5-VL: 16-pixel patches, 2x2 merge -> one visual token per 32x32 pixels
MIN_IMAGE_TOKENS = 4
MAX_IMAGE_TOKENS = 2048
PACK_CHUNK = 1000


def smart_resize(width: int, height: int, factor: int = IMAGE_FACTOR, min_tokens: int = MIN_IMAGE_TOKENS,
                 max_tokens: int = MAX_IMAGE_TOKENS) -> tuple[int, int]:
    """Size (multiple of ``factor`` on both sides) the image is resized to, keeping its aspect ratio and
    ``min_tokens <= tokens <= max_tokens`` (Qwen-VL ``smart_resize``)."""
    min_pixels, max_pixels = min_tokens * factor * factor, max_tokens * factor * factor
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return w, h


def image_tokens(width: int, height: int, max_tokens: int = MAX_IMAGE_TOKENS) -> int:
    w, h = smart_resize(width, height, max_tokens=max_tokens)
    return (w // IMAGE_FACTOR) * (h // IMAGE_FACTOR)


def to_conversation(record: dict, images: Sequence[Any]) -> list[dict]:
    """Messages with ``<image>`` markers -> processor chat format, the images (in order) before the text."""
    conversation, used = [], 0
    for msg in record["messages"]:
        text = msg["content"]
        n = text.count("<image>")
        content = [{"type": "image", "image": img} for img in images[used : used + n]]
        used += n
        content.append({"type": "text", "text": text.replace("<image>", "")})
        conversation.append({"role": msg["role"], "content": content})
    return conversation


class JsonlIndex:
    """Random access to JSONL records through the byte offsets of ``<jsonl>.index.npz``."""

    def __init__(self, path: str):
        self.path = path
        meta = np.load(path + ".index.npz")
        self.offsets, self.lengths = meta["offsets"], meta["lengths"]
        self._file = None

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, i: int) -> dict:
        if self._file is None:  # opened lazily, once per dataloader worker
            self._file = open(self.path, "rb")
        self._file.seek(int(self.offsets[i]))
        return json.loads(self._file.readline())

    def __getstate__(self):
        return {**self.__dict__, "_file": None}


def pack_indices(lengths: np.ndarray, max_length: int, seed: int = 0) -> list[np.ndarray]:
    """Bin record indices into packs of total length <= ``max_length`` (first-fit-decreasing per chunk of
    ``PACK_CHUNK`` shuffled records; a chunk's last, least-filled bin is carried into the next chunk)."""
    import binpacking

    order = np.random.default_rng(seed).permutation(np.nonzero(lengths <= max_length)[0])
    packs, carry = [], []
    for start in range(0, len(order), PACK_CHUNK):
        items = {int(i): int(lengths[i]) for i in list(order[start : start + PACK_CHUNK]) + carry}
        bins = [list(b) for b in binpacking.to_constant_volume(items, max_length)]
        carry = bins.pop() if start + PACK_CHUNK < len(order) else []
        packs += bins
    if carry:
        packs.append(carry)
    return [np.array(sorted(p), dtype=np.int64) for p in packs]


def cached_packs(path: str, lengths: np.ndarray, max_length: int, seed: int) -> list[np.ndarray]:
    """:func:`pack_indices`, cached next to the data as ``<path>.packs.<max_length>.<seed>.npz``.

    The cache records the size and mtime of ``<path>.index.npz`` and is rebuilt when they change. Under
    torch.distributed, rank 0 builds it while the other ranks wait, then every rank loads it; when the directory
    is not writable the packs are computed in place.
    """
    import torch.distributed as dist

    stat = os.stat(path + ".index.npz")
    tag = np.array([stat.st_size, int(stat.st_mtime), PACK_CHUNK], dtype=np.int64)
    cache = f"{path}.packs.{max_length}.{seed}.npz"

    def load():
        try:
            meta = np.load(cache)
        except (OSError, ValueError):
            return None
        if not np.array_equal(meta["tag"], tag):
            return None
        return np.split(meta["rows"], meta["bounds"][1:-1])

    distributed = dist.is_available() and dist.is_initialized()
    if (packs := load()) is not None:
        return packs
    if not distributed or dist.get_rank() == 0:
        packs = pack_indices(lengths, max_length, seed)
        bounds = np.cumsum([0] + [len(p) for p in packs])
        try:
            with open(cache + ".tmp", "wb") as f:
                np.savez(f, rows=np.concatenate(packs), bounds=bounds, tag=tag)
            os.replace(cache + ".tmp", cache)
        except OSError:
            pass
    if distributed:
        dist.barrier()
    if packs is None:
        packs = load() or pack_indices(lengths, max_length, seed)
    return packs


class PackedSFTDataset(torch.utils.data.Dataset):
    """Item ``i`` is a pack of conversations; ``num_items`` may exceed the number of packs (more epochs)."""

    def __init__(self, path: str, num_items: int, max_length: int, image_pool, processor, max_image_tokens: int,
                 seed: int = 1234):
        self.index = JsonlIndex(path)
        self.packs = cached_packs(path, self.index.lengths, max_length, seed)
        self.num_items = num_items
        self.seed = seed
        self.image_pool = image_pool
        self.max_image_tokens = max_image_tokens
        self.collate_fn = PackCollator(processor, max_image_tokens)
        self._epoch, self._perm = -1, None

    def __len__(self) -> int:
        return self.num_items

    def _pack(self, i: int) -> np.ndarray:
        epoch, pos = divmod(i, len(self.packs))
        if epoch != self._epoch:
            self._epoch = epoch
            self._perm = np.random.default_rng(self.seed + epoch).permutation(len(self.packs))
        return self.packs[self._perm[pos]]

    def __getitem__(self, i: int) -> list[dict]:
        examples = []
        for r in self._pack(i):
            record = self.index[int(r)]
            images = []
            for ref in record.get("images", []):
                image = self.image_pool.load(ref)
                images.append(image.resize(smart_resize(*image.size, max_tokens=self.max_image_tokens), Image.BICUBIC))
            examples.append({"conversation": to_conversation(record, images), "length": int(self.index.lengths[r])})
        return examples


class PackCollator:
    """Packs -> padded rows, one per conversation (all packs of the micro-batch together), with the
    attention mask marking real tokens; the training step re-lays the rows out as one packed sequence."""

    def __init__(self, processor, max_image_tokens: int):
        self.processor = processor
        self.max_image_tokens = max_image_tokens

    def __call__(self, packs: list[list[dict]]) -> dict:
        from modeling.data import collate_conversations

        examples = [e for pack in packs for e in pack]
        return collate_conversations(examples, self.processor, self.max_image_tokens)


def measure(record: dict, processor, image_sizes: Sequence[Sequence[int]], max_image_tokens: int) -> int:
    """Token length of a record: its chat-templated text plus the visual tokens of each image."""
    conversation = to_conversation(record, [None] * len(image_sizes))
    text = processor.apply_chat_template(conversation, tokenize=False)
    n_text = len(processor.tokenizer(text, add_special_tokens=False)["input_ids"])
    # Each image is one <|image_pad|> in the template text and becomes image_tokens(...) tokens.
    return n_text + sum(image_tokens(w, h, max_image_tokens) - 1 for w, h in image_sizes)
