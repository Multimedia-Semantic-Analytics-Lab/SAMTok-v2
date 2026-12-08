# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Mask RLE helpers, mask-token extraction, and DGC grouped parsing."""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
from pycocotools import mask as mask_utils

from datalib.mask_tokens import MT_END, MT_START, text_to_codes

_MT_CODE_RE = re.compile(r"<\|mt_(\d{4})\|>")
_MT_PAIR_RE = re.compile(
    re.escape(MT_START) + r"<\|mt_(\d{4})\|><\|mt_(\d{4})\|>" + re.escape(MT_END)
)
_PHRASE_SPLIT_RE = re.compile(r"<p>(.*?)</p>", re.S)


def mask_to_rle(mask: np.ndarray) -> dict[str, Any]:
    """Encode a single ``(H, W)`` binary mask into a JSON-serializable COCO RLE dict."""
    arr = np.asfortranarray(mask.astype(np.uint8))
    rle = mask_utils.encode(arr)
    counts = rle["counts"]
    return {
        "size": [int(rle["size"][0]), int(rle["size"][1])],
        "counts": counts.decode("ascii") if isinstance(counts, bytes) else str(counts),
    }


def masks_to_rles(masks: np.ndarray) -> list[dict[str, Any]]:
    """Encode ``(N, H, W)`` binary masks into a list of COCO RLE dicts."""
    return [mask_to_rle(m) for m in masks]


def rle_to_mask(rle: dict[str, Any]) -> np.ndarray:
    """Decode a compressed or uncompressed COCO RLE dict into a ``(H, W)`` uint8 mask."""
    obj = dict(rle)
    counts = obj["counts"]
    if isinstance(counts, list):
        h, w = int(obj["size"][0]), int(obj["size"][1])
        obj = mask_utils.frPyObjects(obj, h, w)
    elif isinstance(counts, str):
        obj["counts"] = counts.encode("ascii")
    decoded = mask_utils.decode(obj)
    if decoded.ndim == 3:
        decoded = decoded[..., 0]
    return decoded.astype(np.uint8)


def rles_to_masks(rles: Sequence[dict[str, Any]]) -> np.ndarray:
    """Decode a non-empty sequence of COCO RLE dicts into ``(N, H, W)`` uint8."""
    return np.stack([rle_to_mask(r) for r in rles], axis=0)


def decode_coco_mask(segmentation: Any, height: int, width: int) -> np.ndarray:
    """Decode any COCO segmentation representation (RLE dict, polygon list, or empty) -> ``(H, W)`` uint8."""
    if segmentation is None or segmentation == [] or segmentation == {}:
        return np.zeros((height, width), dtype=np.uint8)
    if isinstance(segmentation, dict):
        return rle_to_mask(segmentation)
    if isinstance(segmentation, list):
        if not segmentation:
            return np.zeros((height, width), dtype=np.uint8)
        if isinstance(segmentation[0], dict):
            return union_masks([rle_to_mask(s) for s in segmentation], shape=(height, width))
        rles = mask_utils.frPyObjects(segmentation, height, width)
        merged = mask_utils.merge(rles) if isinstance(rles, list) else rles
        decoded = mask_utils.decode(merged)
        if decoded.ndim == 3:
            decoded = decoded[..., 0]
        return decoded.astype(np.uint8)
    raise TypeError(f"Unsupported segmentation format: {type(segmentation).__name__}")


def union_masks(
    masks: Sequence[np.ndarray],
    shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Bitwise union of binary masks; returns an all-zero ``shape`` mask when ``masks`` is empty."""
    if not masks:
        if shape is None:
            raise ValueError("shape is required when masks is empty")
        return np.zeros(shape, dtype=np.uint8)
    out = np.zeros(shape if shape is not None else masks[0].shape, dtype=bool)
    for m in masks:
        arr = np.asarray(m, dtype=bool)
        if arr.shape != out.shape:
            raise ValueError(f"Mask shape {arr.shape} != expected {out.shape}")
        out |= arr
    return out.astype(np.uint8)


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, float]:
    """Return ``(intersection, union, iou)`` for two binary masks (both-empty -> IoU 1.0)."""
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"Mask shape mismatch: pred {p.shape} vs gt {g.shape}")
    inter = int(np.logical_and(p, g).sum())
    uni = int(np.logical_or(p, g).sum())
    return inter, uni, (1.0 if uni == 0 else inter / uni)


def parse_answer_part(text: str, *, think: bool = False) -> str:
    """Extract the post-reasoning answer span from a model completion.

    When ``think=True`` (or an unclosed ``<think>`` tag appears), an unclosed reasoning block returns
    ``""`` so candidate mask tokens written inside reasoning are never decoded as final predictions.
    """
    text = text.split("<|im_end|>")[0].split("<|endoftext|>")[0]
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]
    if think or "<think>" in text:
        return ""
    return text


def _fix_mt_format(text: str) -> str:
    """Repair truncated or overlong depth-2 mask token groups before fallback parsing."""
    text = re.sub(
        r"(<\|mt_start\|>)(<\|mt_\d+\|>)(<\|mt_\d+\|>)(?:<\|mt_\d+\|>)+<\|mt_end\|>",
        r"\1\2\3<|mt_end|>",
        text,
    )
    text = re.sub(
        r"(<\|mt_start\|>)(<\|mt_\d+\|>)(<\|mt_end\|>)",
        r"\1\2<|mt_9999|><|mt_end|>",
        text,
    )
    text = re.sub(
        r"(<\|mt_start\|>)(<\|mt_\d+\|>)(?!<\|mt_)",
        r"\1\2<|mt_9999|><|mt_end|>",
        text,
    )
    return text


def extract_mask_codes(
    text: str,
    codebook_size: int = 2048,
    codebook_depth: int = 2,
    *,
    single: bool = False,
) -> list[list[int]]:
    """Parse per-mask RVQ code groups from ``text``.

    Well-formed ``<|mt_start|><|mt_XXXX|><|mt_YYYY|><|mt_end|>`` spans are parsed directly via
    :func:`datalib.mask_tokens.text_to_codes`. If none are found (e.g. a slightly malformed group),
    falls back to token-level remapping matching the official segmentation evaluation protocol.
    """
    codes = text_to_codes(text, codebook_size=codebook_size, codebook_depth=codebook_depth)
    if codes:
        return codes[:1] if single else codes

    raw_ids = [int(x) for x in _MT_CODE_RE.findall(text)]
    if not raw_ids:
        return []

    if single:
        remap = [-1] * codebook_depth
        for qid in raw_ids:
            d = qid // codebook_size
            if 0 <= d < codebook_depth:
                remap[d] = qid % codebook_size
        if remap[0] == -1:
            return []
        cut = remap.index(-1) if -1 in remap else codebook_depth
        return [[c if i < cut else 0 for i, c in enumerate(remap)]]

    if len(raw_ids) % codebook_depth != 0 and codebook_depth == 2:
        repaired = _fix_mt_format(text)
        raw_ids = [int(x) for pair in _MT_PAIR_RE.findall(repaired) for x in pair]
    if not raw_ids or len(raw_ids) % codebook_depth != 0:
        return []

    groups: list[list[int]] = []
    for g in range(len(raw_ids) // codebook_depth):
        chunk = raw_ids[g * codebook_depth : (g + 1) * codebook_depth]
        remapped = [qid - d * codebook_size for d, qid in enumerate(chunk)]
        if not (0 <= remapped[0] < codebook_size):
            continue
        groups.append([c if 0 <= c < codebook_size else 0 for c in remapped])
    return groups


def clean_grounded_caption(text: str) -> str:
    """Strip markup tags (``<p>``, ``</p>``, ``<|mt_*|>``, ``<think>...</think>``) from a caption."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<.*?>", "", text.replace("\n", " "))
    return " ".join(text.split()).strip("'").strip()


def parse_grouped_dgc(
    text: str,
    codebook_size: int = 2048,
    codebook_depth: int = 2,
) -> tuple[str, list[dict[str, Any]]]:
    """Parse a dense grounded caption into ``(clean_caption, groundings)``.

    Splits ``text`` at ``<p>phrase</p>`` boundaries and associates each phrase with all object token
    groups emitted immediately after it before the next ``<p>`` tag. Each entry in ``groundings`` is
    ``{"phrase": str, "codes": list[list[int]]}``.
    """
    answer = parse_answer_part(text, think=False)
    parts = _PHRASE_SPLIT_RE.split(answer)  # [pre, phrase1, chunk1, phrase2, chunk2, ...]
    groundings: list[dict[str, Any]] = []
    for k in range(1, len(parts), 2):
        phrase = parts[k].strip()
        chunk = parts[k + 1] if k + 1 < len(parts) else ""
        codes = extract_mask_codes(
            chunk, codebook_size=codebook_size, codebook_depth=codebook_depth, single=False
        )
        groundings.append({"phrase": phrase, "codes": codes})
    return clean_grounded_caption(answer), groundings
