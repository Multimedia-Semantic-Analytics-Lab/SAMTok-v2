# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Build the GRES evaluation files read by ``jobs/eval/eval_seg.py --task gres``.

    hf download FudanCVL/gRefCOCO --repo-type dataset --local-dir data/grefcoco_raw
    python jobs/data/build_grefcoco.py --raw-dir data/grefcoco_raw --out-dir "$EVAL_DATA_ROOT/grefcoco"

Writes ``grefcoco_{val,testA,testB}.json``: one item per referring expression with the union mask of its
targets (empty for no-target expressions). Items follow the order of the official gRefCOCO loader
(``grefer.py``), so an item's index is its sample id. Images are COCO train2014 file names, resolved against
``--image-dir`` at evaluation time.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from pycocotools import mask as mask_utils


def segmentation_mask(seg, h: int, w: int) -> np.ndarray | None:
    """(h, w) mask of a COCO segmentation; None for an annotation with no valid polygon."""
    if len(seg) == 0:
        return np.zeros((h, w), dtype=np.uint8)
    if isinstance(seg, dict):
        rle = mask_utils.frPyObjects(seg, h, w) if isinstance(seg["counts"], list) else seg
    else:
        polygons = [p for p in seg if len(p) % 2 == 0 and len(p) >= 6]
        if not polygons:
            return None
        rle = mask_utils.frPyObjects(polygons, h, w)
    m = mask_utils.decode(rle)
    return m.sum(axis=2) if m.ndim == 3 else m


def build_split(refs: list[dict], anns: dict, images: dict, split: str) -> list[dict]:
    split_refs = {}
    for ref in refs:
        if ref["split"] == split:
            split_refs[ref["ref_id"]] = ref
    split_refs = list(split_refs.values())
    image_ids = list(set(ref["image_id"] for ref in split_refs))  # grefer.getImgIds
    img2refs: dict[int, list[dict]] = {}
    for ref in split_refs:
        img2refs.setdefault(ref["image_id"], []).append(ref)

    items = []
    for image_id in image_ids:
        image = images[image_id]
        h, w = image["height"], image["width"]
        for ref in img2refs.get(image_id, []):
            if ref["ann_id"] == [-1]:
                mask = np.zeros((h, w), dtype=np.uint8)
            else:
                parts = [segmentation_mask(anns[a]["segmentation"], h, w) for a in ref["ann_id"]]
                parts = [p for p in parts if p is not None]
                mask = np.sum(parts, axis=0) if parts else np.zeros((h, w), dtype=np.uint8)
            rle = mask_utils.encode(np.asfortranarray((mask > 0).astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("utf-8")
            for sent in ref["sentences"]:
                items.append({"image": image["file_name"], "phrase": sent["sent"].strip().lower(), "segmentation": rle})
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", required=True, help="directory with grefs(unc).json and instances.json")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "testA", "testB"])
    args = parser.parse_args()

    refs = json.load(open(os.path.join(args.raw_dir, "grefs(unc).json")))
    instances = json.load(open(os.path.join(args.raw_dir, "instances.json")))
    anns = {a["id"]: a for a in instances["annotations"]}
    images = {im["id"]: im for im in instances["images"]}
    os.makedirs(args.out_dir, exist_ok=True)
    for split in args.splits:
        items = build_split(refs, anns, images, split)
        out = os.path.join(args.out_dir, f"grefcoco_{split}.json")
        with open(out, "w") as f:
            json.dump(items, f)
        print(f"{split}: {len(items)} expressions -> {out}")


if __name__ == "__main__":
    main()
