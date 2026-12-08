# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Grounded dense captions (GCG format) for stage-1 SFT.

A dense caption with phrase -> object associations becomes an answer in which each grounding phrase is
wrapped as ``<p>phrase</p>`` and followed by the mask tokens of its object(s)::

    A man riding <p>a horse</p><|mt_start|><|mt_0011|><|mt_2059|><|mt_end|> on a beach.
"""

from __future__ import annotations

import random
import re
import zlib
from typing import Optional, Sequence

from datalib.mask_tokens import codes_to_text

OBJ_RE = re.compile(r"<obj(\d{3})>")
P_OPEN, P_CLOSE = "<p>", "</p>"

GROUNDED_PROMPTS = [
    "Describe this image in detail. For each object you mention, output its "
    "segmentation mask inline, right after the phrase that refers to it.",
    "Give a detailed description of this image. Whenever you name an object, "
    "immediately follow it with that object's segmentation mask.",
    "Describe the image thoroughly, and ground every object you mention by "
    "emitting its segmentation mask right after the corresponding phrase.",
    "Write a detailed, grounded caption: describe the scene and, for each object "
    "referred to, place its segmentation mask directly after the phrase.",
    "Caption this image in detail. For each referred object, output the "
    "segmentation mask inline immediately following its mention.",
]

# Leading connectives dropped from a grounding phrase.
_LEAD_DROP = re.compile(r"^(?:and|but|or|then|also|which|who|while|with|where|here|there)\b[\s,]*", re.I)


def referenced_objects(associations: Sequence[dict], object_ids: set, max_objects: int) -> list:
    """Ids of the objects referenced by the associations, in first-mention order."""
    ids = []
    for a in associations:
        for oid in a.get("obj_ids", []):
            if oid in object_ids and oid not in ids:
                ids.append(oid)
    return ids[:max_objects]


def mark_objects(caption: str, associations: Sequence[dict], codes_by_id: dict) -> Optional[tuple[str, list]]:
    """Insert ``<objNNN>`` markers after each associated phrase (1-based, reading order).

    Returns (marked caption, codes of object N-1 for marker N), or None when no association has a mask.
    """
    events, cursor = [], 0
    for a in associations:
        oids = [oid for oid in a.get("obj_ids", []) if oid in codes_by_id]
        if not oids:
            continue
        p = caption.find(a["phrase"], cursor)
        if p < 0:
            p = caption.find(a["phrase"])
        pos = p + len(a["phrase"]) if p >= 0 else len(caption)
        if p >= 0:
            cursor = pos
        events.append((pos, oids))
    if not events:
        return None
    events.sort(key=lambda e: e[0])
    object_codes, parts, last = [], [], 0
    for pos, oids in events:
        markers = ""
        for oid in oids:
            object_codes.append(codes_by_id[oid])
            markers += f"<obj{len(object_codes):03d}>"
        parts += [caption[last:pos], markers]
        last = pos
    parts.append(caption[last:])
    return "".join(parts), object_codes


def phrase_before(caption: str, marker: int, n_words: int = 6) -> str:
    """The noun phrase ending at ``<obj{marker:03d}>``: text since the previous marker, cut to its last
    clause (at .!?;: but not commas), then to its last ``n_words`` words, without a leading connective."""
    m = re.search(rf"<obj{marker:03d}>", caption)
    if not m:
        return ""
    prev_end = 0
    for pm in OBJ_RE.finditer(caption[: m.start()]):
        prev_end = pm.end()
    span = OBJ_RE.sub("", caption[prev_end : m.start()])
    span = re.split(r"[.!?;:]", span)[-1]
    # Drop a leading clause ending in a comma when the rest starts with an article.
    span = re.sub(r"^.*?,\s+(?:and\s+)?(?=(?:a|an|the)\b)", "", span, count=1, flags=re.I)
    span = " ".join(span.split()[-n_words:])
    return _LEAD_DROP.sub("", span).strip(" ,.;:")


def to_gcg(marked_caption: str, object_codes: Sequence[Sequence[int]], codebook_size: int = 2048) -> str:
    """Replace each marker by ``<p>phrase</p>`` + mask tokens, wrapping the phrase in place."""
    out, prev_end = [], 0
    for m in OBJ_RE.finditer(marked_caption):
        idx = int(m.group(1)) - 1
        seg = marked_caption[prev_end : m.start()]
        prev_end = m.end()
        if not 0 <= idx < len(object_codes):
            out.append(seg)
            continue
        block = codes_to_text(object_codes[idx], codebook_size)
        phrase = phrase_before(marked_caption, idx + 1)
        pos = seg.rfind(phrase) if phrase else -1
        if pos >= 0:
            out.append(seg[:pos] + f"{P_OPEN}{phrase}{P_CLOSE}" + block + seg[pos + len(phrase) :])
        elif phrase:
            out.append(seg + f"{P_OPEN}{phrase}{P_CLOSE}" + block)
        else:
            out.append(seg + block)
    out.append(marked_caption[prev_end:])
    return "".join(out)


def build_example(key: str, caption: str, associations: Sequence[dict], codes_by_id: dict, image: str,
                  codebook_size: int = 2048) -> Optional[dict]:
    """One SFT example ``{"messages": [...], "images": [image]}``; the prompt is picked by a key-seeded rng."""
    marked = mark_objects(caption, associations, codes_by_id)
    if marked is None:
        return None
    prompt = random.Random(zlib.crc32(key.encode())).choice(GROUNDED_PROMPTS)
    return {
        "messages": [
            {"role": "user", "content": "<image>\n" + prompt},
            {"role": "assistant", "content": to_gcg(*marked, codebook_size=codebook_size)},
        ],
        "images": [image],
    }
