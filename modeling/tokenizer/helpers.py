# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Image-level helpers around RegionTokenizer: region prompts -> mask tokens, generated text -> masks.

The tokenizer sees every image stretched to 1024 x 1024 (bicubic), as in training, so box and point
coordinates normalized by the original width and height carry over unchanged.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image

from datalib.mask_tokens import codes_to_text, text_to_codes

CODEC_RESOLUTION = 1024
_PHRASE_RE = re.compile(r"<p>(.*?)</p>", re.S)


def codec_pixels(image: Image.Image, device: torch.device | str) -> torch.Tensor:
    """``image`` as the tokenizer input: (1, 3, 1024, 1024) uint8."""
    arr = np.asarray(image.convert("RGB").resize((CODEC_RESOLUTION, CODEC_RESOLUTION), Image.Resampling.BICUBIC))
    return torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].to(device)


def answer_part(text: str) -> str:
    """The final answer of a generation: the text after the last ``</think>``, without end-of-turn tokens."""
    text = text.split("<|im_end|>")[0].split("<|endoftext|>")[0]
    return text.rsplit("</think>", 1)[-1]


def encode_regions(
    codec,
    image: Image.Image,
    masks: Optional[np.ndarray] = None,
    boxes: Optional[Sequence[Sequence[float]]] = None,
    points: Optional[Sequence[Sequence[Sequence[float]]]] = None,
) -> list[str]:
    """Mask-token strings for N regions of ``image``.

    Each region is given by any combination of a binary mask (``masks``: (N, H, W) at the image resolution),
    a box (``boxes``: (N, 4) pixel ``[x1, y1, x2, y2]``) and foreground points (``points``: (N, P, 2) pixel
    ``[x, y]``). Returns one ``<|mt_start|><|mt_XXXX|><|mt_YYYY|><|mt_end|>`` string per region.
    """
    device = codec.device
    w, h = image.size
    scale = torch.tensor([w, h], dtype=torch.float32, device=device)
    mask_t = torch.from_numpy(np.asarray(masks, dtype=bool)).to(device) if masks is not None else None
    box_t = torch.tensor(boxes, dtype=torch.float32, device=device).reshape(-1, 4) / scale.repeat(2) if boxes is not None else None
    point_t = None
    if points is not None:
        point_t = torch.tensor(points, dtype=torch.float32, device=device)
        point_t = point_t.reshape(point_t.shape[0], -1, 2) / scale
    codes = codec.encode_prompts(codec_pixels(image, device), masks=mask_t, boxes=box_t, points=point_t)
    return [codes_to_text(c, codec.config.codebook_size) for c in codes.tolist()]


def decode_masks(codec, image: Image.Image, text: str) -> np.ndarray:
    """Binary masks (N, H, W) at the image resolution, one per mask-token group in the answer part of ``text``."""
    w, h = image.size
    codes = text_to_codes(answer_part(text), codec.config.codebook_size, codec.config.codebook_depth)
    if not codes:
        return np.zeros((0, h, w), dtype=bool)
    codes_t = torch.tensor(codes, dtype=torch.long, device=codec.device)
    logits = codec.decode(codec_pixels(image, codec.device), [codes_t], output_size=(h, w))[0]
    return (logits > 0).cpu().numpy()


def parse_grounded_caption(text: str) -> tuple[str, list[tuple[str, list[int]]]]:
    """Split a dense grounded caption into its plain text and ``(phrase, mask indices)`` pairs.

    Mask indices refer to the masks returned by :func:`decode_masks` for the same text; a phrase owns the
    mask groups written right after its ``</p>``.
    """
    answer = answer_part(text)
    parts = _PHRASE_RE.split(answer)  # [before, phrase_1, after_1, phrase_2, after_2, ...]
    index = len(text_to_codes(parts[0]))
    phrases = []
    for k in range(1, len(parts), 2):
        n = len(text_to_codes(parts[k + 1])) if k + 1 < len(parts) else 0
        phrases.append((parts[k].strip(), list(range(index, index + n))))
        index += n
    caption = " ".join(re.sub(r"<[^>]*>", "", answer).split())
    return caption, phrases
