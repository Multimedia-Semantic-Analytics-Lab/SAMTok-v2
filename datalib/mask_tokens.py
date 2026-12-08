# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Text form of mask codes: ``<|mt_start|><|mt_XXXX|><|mt_YYYY|><|mt_end|>``.

Code ``c`` of residual depth ``d`` becomes ``<|mt_{d * codebook_size + c:04d}|>``, so with the released
codec (depth 2, codebook 2048) the vocabulary is ``<|mt_start|>``, ``<|mt_end|>`` and ``<|mt_0000|>`` ...
``<|mt_4095|>``: 4,098 tokens added to the MLLM tokenizer.
"""

from __future__ import annotations

import re
from typing import Sequence

MT_START = "<|mt_start|>"
MT_END = "<|mt_end|>"
_CODE_RE = re.compile(r"<\|mt_(\d{4})\|>")
_SPAN_RE = re.compile(re.escape(MT_START) + r"((?:<\|mt_\d{4}\|>)*)" + re.escape(MT_END))


def mask_vocab(codebook_size: int = 2048, codebook_depth: int = 2) -> list[str]:
    """All mask tokens, in the order they are added to the tokenizer."""
    return [MT_START] + [f"<|mt_{i:04d}|>" for i in range(codebook_size * codebook_depth)] + [MT_END]


def codes_to_text(codes: Sequence[int], codebook_size: int = 2048) -> str:
    """One mask's codes (one per depth) -> its token string."""
    return MT_START + "".join(f"<|mt_{d * codebook_size + int(c):04d}|>" for d, c in enumerate(codes)) + MT_END


def text_to_codes(text: str, codebook_size: int = 2048, codebook_depth: int = 2) -> list[list[int]]:
    """All well-formed mask spans in ``text`` -> per-mask codes; malformed spans are skipped."""
    masks = []
    for span in _SPAN_RE.finditer(text):
        ids = [int(i) for i in _CODE_RE.findall(span.group(1))]
        if len(ids) != codebook_depth or any(i // codebook_size != d for d, i in enumerate(ids)):
            continue
        masks.append([i % codebook_size for i in ids])
    return masks
