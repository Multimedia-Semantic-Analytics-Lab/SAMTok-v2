# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Portable prompt-only MOPD records, shared by data preparation and inference."""

from __future__ import annotations

import copy
from pathlib import Path

TEACHERS = {
    "res": "seg",
    "gres": "seg",
    "mrrs": "seg",
    "region_caption": "region_caption",
    "vqa": "vqa",
    "dgc": "dgc",
}


def image_uri(image, image_root=None, image_mode: str = "files") -> str:
    ref = image.get("image", image.get("path")) if isinstance(image, dict) else image
    if not isinstance(ref, str) or not ref:
        raise ValueError("Each image must be a path or a samtok-key:// URI")
    if ref.startswith("samtok-key://"):
        return ref
    if ref.startswith("samtok-file://"):
        relative = Path(ref.removeprefix("samtok-file://"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("samtok-file:// requires a path relative to the image root")
        return ref
    if "://" in ref:
        raise ValueError("Download remote images first or use a keyed TFRecord URI")
    path = Path(ref)
    if image_mode == "keys":
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("TFRecord keys must not be filesystem paths")
        return "samtok-key://" + ref
    if path.is_absolute():
        if not image_root:
            raise ValueError("Absolute image paths require --image-root for portable rebasing")
        path = path.resolve().relative_to(Path(image_root).resolve())
    if ".." in path.parts:
        raise ValueError("Image references must stay inside --image-root")
    return "samtok-file://" + path.as_posix()


def convert_record(
    row: dict,
    *,
    index: int,
    image_root=None,
    min_pixels: int = 4096,
    max_pixels: int = 2097152,
    image_mode: str = "files",
) -> dict:
    domain = row.get("data_source")
    if domain not in TEACHERS:
        raise ValueError(f"Unknown data_source: {domain}; expected one of {list(TEACHERS)}")
    # JSONL SFT exports contain a target answer; existing prompt-only records do not.
    messages = copy.deepcopy(row.get("prompt", row.get("messages")))
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty messages or prompt list")
    for message in messages:
        if message.get("role") not in ("system", "user", "assistant") or not isinstance(message.get("content"), str):
            raise ValueError("Messages require role and plain string content")
    target = row.get("reward_model", {}).get("ground_truth", "")
    if "prompt" not in row and messages[-1]["role"] == "assistant":
        target = messages.pop()["content"]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("The generation prompt must end in a user turn")
    images = row.get("images", [])
    if not images or sum(m["content"].count("<image>") for m in messages) != len(images):
        raise ValueError("Image count must match <image> placeholders across the conversation")
    sample_id = str(row.get("id", index))
    return {
        "data_source": domain,
        "teacher_key": TEACHERS[domain],
        "prompt": messages,
        "images": [
            {"image": image_uri(im, image_root, image_mode), "min_pixels": min_pixels, "max_pixels": max_pixels}
            for im in images
        ],
        "reward_model": {"style": "rule", "ground_truth": target},
        "extra_info": {"source": domain, "index": index, "sample_id": sample_id},
    }


def allocate(total: int, weights: list[int]) -> list[int]:
    if total < 0 or not weights or any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Expected a nonnegative total and nonnegative weights with positive sum")
    denominator = sum(weights)
    counts = [total * weight // denominator for weight in weights]
    order = sorted(range(len(weights)), key=lambda i: total * weights[i] % denominator, reverse=True)
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts
