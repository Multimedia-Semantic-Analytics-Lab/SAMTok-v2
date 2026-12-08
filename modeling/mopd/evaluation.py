# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Prediction serialization and offline metrics; no network judge or hidden data roots."""
import re

import numpy as np
from pycocotools import mask as mask_utils

from datalib.mask_tokens import text_to_codes


def answer_part(text, *, open_think=False):
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    elif open_think or "<think>" in text:
        return ""
    match = re.search(r"<answer>(.*?)</answer>", text, re.S)
    return (match.group(1) if match else text).strip()


def encode_mask(mask):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": rle["size"], "counts": rle["counts"].decode("ascii")}


def decode_mask(rle):
    rle = dict(rle)
    if isinstance(rle["counts"], list):
        rle = mask_utils.frPyObjects(rle, *rle["size"])
    elif isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("ascii")
    return mask_utils.decode(rle).astype(bool)


def union_masks(rles, size):
    result = np.zeros(size, dtype=bool)
    for rle in rles:
        mask = decode_mask(rle)
        if mask.shape != tuple(size):
            raise ValueError(f"Mask resolution {mask.shape} != expected {size}")
        result |= mask
    return result


def segmentation_score(prediction, reference):
    size = reference["image_size"]  # [height, width]
    gt = union_masks(reference["masks"], size)
    pred = union_masks(prediction["masks"], size)
    intersection = int((gt & pred).sum())
    union = int((gt | pred).sum())
    return {"intersection": intersection, "union": union,
            "iou": intersection / union if union else 1.0,
            "gt_empty": not bool(gt.any()), "pred_empty": not bool(pred.any())}


def normalize_answer(answer):
    return " ".join(re.sub(r"[^\w\s]", " ", answer.lower()).split())


def exact_match(answer, references):
    if not references:
        raise ValueError("Text scoring requires at least one reference answer")
    return float(any(normalize_answer(answer) == normalize_answer(ref) for ref in references))


def grounded_phrases(answer, codes, masks):
    """Attach decoded masks to <p>phrase</p> spans without changing mask order."""
    spans = re.finditer(r"<p>(.*?)</p>((?:\s*<\|mt_start\|>(?:<\|mt_\d{4}\|>)+<\|mt_end\|>)+)", answer, re.S)
    result = []
    for span in spans:
        before = len(text_to_codes(answer[:span.start(2)]))
        n = len(text_to_codes(span.group(2)))
        result.append({"phrase": span.group(1), "codes": codes[before:before+n], "masks": masks[before:before+n]})
    return result


def lexical_match(a, b):
    stop = set("a an the of with and in on at to for is are was this that there be by from as it its his her their two three some many group pair".split())
    def tokens(text):
        return [w[:-1] if len(w) > 3 and w.endswith("s") else w
                for w in normalize_answer(text).split() if w not in stop and len(w) > 1]
    a, b = tokens(a), tokens(b)
    return bool(a and b and (a[-1] == b[-1] or set(a) <= set(b) or set(b) <= set(a)))


def dgc_score(prediction, reference, threshold=0.5):
    """Greedy phrase+mask matching. Lexical diagnostic only, not an LLM judge score."""
    size = reference["image_size"]
    expected = reference["groundings"]
    actual = prediction["groundings"]
    gt_masks = [union_masks(g["masks"], size) for g in expected]
    used, matches = set(), []
    for grounding in actual:
        pred = union_masks(grounding["masks"], size)
        candidates = []
        for i, gt in enumerate(gt_masks):
            union = (pred | gt).sum()
            iou = float((pred & gt).sum() / union) if union else 0.0
            if i not in used and iou >= threshold and lexical_match(grounding["phrase"], expected[i]["phrase"]):
                candidates.append((iou, i))
        if candidates:
            iou, i = max(candidates)
            used.add(i)
            matches.append(iou)
    return {"grounded_recall_lex": len(matches) / len(expected) if expected else 0.0,
            "grounded_precision_lex": len(matches) / len(actual) if actual else 0.0,
            "matched_miou_lex": float(np.mean(matches)) if matches else 0.0}
