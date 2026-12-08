# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark prompt protocols and REGC zoom-in crop builder (Appendix C)."""

from __future__ import annotations

import hashlib
import io
import re
from typing import Any, Sequence

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

# --- Segmentation evaluation protocols (Appendix C.2, Table 6) ---

RES_PROMPT_V2 = "Segment one COCO instance: {phrase}"
RES_PROMPT_STD = "Please segment {phrase} in this image."
GRES_PROMPT_V2 = "Segment all matching COCO instances, or say none: {phrase}"
GRES_PROMPT_STD = "Please segment: {phrase}"
MRRS_SUFFIX_V2 = " Always output a mask."
NO_TARGET_ANSWER = "There is no such object in the image."

_MASK_SLOT_RE = re.compile(r"\{MASK\d+\}")

# --- Dense Grounded Captioning prompt (Appendix C.4) ---

DGC_PROMPT = (
    "Describe this image in detail. For each object you mention, output its "
    "segmentation mask inline, right after the phrase that refers to it."
)

# --- Region Captioning / DLC-Bench prompts & crop rules (Appendix C.3) ---

REGION_CAPTION_TEMPLATES = (
    "<image>\nDescribe the region {region} in detail.",
    "<image>\nProvide a detailed caption for the region {region}.",
    "<image>\nWhat is shown in the region {region}? Describe it thoroughly.",
    "<image>\nGive a comprehensive description of {region}.",
    "<image>\nTell me about the area {region} in this image, in detail.",
    "<image>\nWrite a detailed description of what appears at {region}.",
    "<image>\nExplain in detail what the region {region} contains.",
    "<image>\nCharacterize the region {region} as completely as you can.",
)

ZOOM_CAPTION_TEMPLATES = (
    "<image>\n{full}\nProvide a detailed description of the masked region.",
    "<image>\n{full}\nWhat are the details of the masked area?",
    "<image>\n{full}\nGive a detailed description of the masked region.",
    "<image>\n{full}\nDescribe the masked area comprehensively.",
    "<image>\nProvide a detailed caption of this region {full}.",
    "<image>\nGiven a detailed description of this region {full}.",
    "<image>\nDescribe the region {full} in detail.",
    "<image>\nProvide a thorough description of this region {full}.",
    "<image>\nProvide detailed information about this region {full}.",
)
ZOOM_SUFFIX = " Zoom in with the perspective as <image>, {crop}."

CROP_MAX_BBOX_FRAC = 0.20
CROP_EXPAND = 1.5
CROP_MAX_ASPECT = 4.0
CROP_MIN_SIDE = 112
CROP_MAX_LONG = 1024


def validate_protocol(protocol: str) -> str:
    if protocol not in ("v2", "std"):
        raise ValueError(f"protocol must be 'v2' or 'std', got {protocol!r}")
    return protocol


def format_res_prompt(phrase: str, protocol: str = "v2") -> str:
    validate_protocol(protocol)
    template = RES_PROMPT_V2 if protocol == "v2" else RES_PROMPT_STD
    return template.format(phrase=phrase)


def format_gres_prompt(phrase: str, protocol: str = "v2") -> str:
    validate_protocol(protocol)
    template = GRES_PROMPT_V2 if protocol == "v2" else GRES_PROMPT_STD
    return template.format(phrase=phrase)


def format_mrrs_turns(turns: Sequence[dict[str, Any]], protocol: str = "v2") -> list[dict[str, Any]]:
    """Format MRRS dialogue turns with ``{MASK<r>}`` history slots under the requested protocol.

    Under ``v2``, appends ``Always output a mask.`` to the first human turn and replaces each
    earlier assistant reply with its mask slots joined by ``", "`` followed by ``"."``.
    """
    validate_protocol(protocol)
    if protocol == "std":
        return [dict(t) for t in turns]
    out: list[dict[str, Any]] = []
    first_human = True
    for turn in turns:
        value = turn["value"]
        role = turn.get("from", turn.get("role"))
        if role in ("human", "user"):
            if first_human:
                if not value.rstrip().endswith(MRRS_SUFFIX_V2.strip()):
                    value = value.rstrip() + MRRS_SUFFIX_V2
                first_human = False
        else:
            slots = _MASK_SLOT_RE.findall(value)
            if not slots:
                raise ValueError(f"MRRS history assistant turn has no mask slot: {value[:80]!r}")
            value = ", ".join(slots) + "."
        out.append({**turn, "value": value})
    return out


def pick_template(pool: Sequence[str], key: Any) -> str:
    """Deterministically pick a template from ``pool`` using ``md5(str(key))``."""
    digest = int(hashlib.md5(str(key).encode("utf-8")).hexdigest(), 16)
    return pool[digest % len(pool)]


def compute_crop_box(
    bbox_xywh: Sequence[float],
    width: int,
    height: int,
    *,
    expand: float = CROP_EXPAND,
    max_aspect: float = CROP_MAX_ASPECT,
    min_side: int = CROP_MIN_SIDE,
) -> list[int]:
    """Expand a tight ``(x, y, w, h)`` box into an integer crop ``[x0, y0, x1, y1)`` inside the image."""
    x, y, w, h = (float(v) for v in bbox_xywh)
    cx, cy = x + w / 2.0, y + h / 2.0
    cw, ch = w * expand, h * expand
    if cw > ch * max_aspect:
        ch = cw / max_aspect
    elif ch > cw * max_aspect:
        cw = ch / max_aspect
    cw, ch = max(cw, float(min_side)), max(ch, float(min_side))
    iw = max(1, min(int(round(cw)), width))
    ih = max(1, min(int(round(ch)), height))
    x0 = min(max(int(round(cx - iw / 2.0)), 0), width - iw)
    y0 = min(max(int(round(cy - ih / 2.0)), 0), height - ih)
    return [x0, y0, x0 + iw, y0 + ih]


def crop_region(
    image: Image.Image,
    mask: np.ndarray,
    *,
    max_long: int = CROP_MAX_LONG,
    max_bbox_frac: float = CROP_MAX_BBOX_FRAC,
    jpeg_quality: int = 95,
) -> tuple[tuple[Image.Image, np.ndarray] | None, dict[str, Any]]:
    """Build the Appendix C.3 zoom-in crop and crop-aligned mask for one target object."""
    h, w = mask.shape[:2]
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    area = int(mask_utils.area(rle))
    bbox = [float(v) for v in mask_utils.toBbox(rle)]
    bbox_frac = (bbox[2] * bbox[3]) / float(max(h * w, 1))
    info: dict[str, Any] = {
        "bbox_xywh": bbox,
        "bbox_frac": bbox_frac,
        "mask_frac": area / float(max(h * w, 1)),
        "eligible": bool(area > 0 and bbox_frac < max_bbox_frac),
    }
    if area == 0:
        return None, info

    box = compute_crop_box(bbox, w, h)
    crop_mask = mask[box[1] : box[3], box[0] : box[2]].astype(np.uint8)
    crop_img = image.crop(box)
    cw, ch = crop_img.size
    resized = max(cw, ch) > max_long
    if resized:
        scale = max_long / float(max(cw, ch))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        crop_img = crop_img.resize((nw, nh), Image.Resampling.LANCZOS)
        crop_mask = np.array(
            Image.fromarray(crop_mask).resize((nw, nh), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
    if int(crop_mask.sum()) == 0:
        info["eligible"] = False
        return None, info

    buf = io.BytesIO()
    crop_img.save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    crop_img = Image.open(buf).convert("RGB")
    info.update(
        crop_box=box,
        crop_size=list(crop_img.size),
        resized=resized,
        crop_mask_frac=float(crop_mask.sum()) / float(max(crop_mask.size, 1)),
    )
    return (crop_img, crop_mask), info


def build_regc_prompt(
    sample_id: Any,
    image: Image.Image,
    full_tokens: str,
    crop: Image.Image | None = None,
    crop_tokens: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Build the raw prompt string and multimodal chat ``content`` list for REGC."""
    if crop is not None and crop_tokens is not None:
        raw = (pick_template(ZOOM_CAPTION_TEMPLATES, sample_id) + ZOOM_SUFFIX).format(
            full=full_tokens, crop=crop_tokens
        )
        _, mid, tail = raw.split("<image>")
        content: list[dict[str, Any]] = [
            {"type": "image", "image": image},
            {"type": "text", "text": mid},
            {"type": "image", "image": crop},
            {"type": "text", "text": tail},
        ]
        return raw, content

    raw = pick_template(REGION_CAPTION_TEMPLATES, sample_id).format(region=full_tokens)
    text = raw.replace("<image>\n", "", 1) if raw.startswith("<image>\n") else raw.replace("<image>", "", 1)
    content = [
        {"type": "image", "image": image},
        {"type": "text", "text": text},
    ]
    return raw, content


def clean_caption(text: str) -> str:
    """Remove reasoning blocks, mask token spans, and EOS markers from a generated region caption."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|mt_start\|>.*?<\|mt_end\|>", "", text, flags=re.S)
    text = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", text)
    return " ".join(text.split()).strip()
