# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Build the MRRS evaluation files read by ``jobs/eval/eval_seg.py --task mrrs``.

    hf download Marlo-Z/SegLLM_dataset --repo-type dataset --local-dir data/segllm \
        --include "conversations_folder/all_data_mix_val/mr_refcoco*_val.json"
    python jobs/data/build_mrrs.py --segllm-dir data/segllm/conversations_folder/all_data_mix_val \
        --instances data/grefcoco_raw/instances.json --out-dir "$EVAL_DATA_ROOT/mrrs"

``--instances`` is the COCO train2014 instance file shipped with gRefCOCO (FudanCVL/gRefCOCO). For each
SegLLM validation conversation (MR-RefCOCO, MR-RefCOCO+, MR-RefCOCOg) and each round r, one item asks for the
round-r target given rounds 0..r-1 as history. Earlier answers are written as ``{MASK<t>}`` slots with their
reference masks, so every evaluated model encodes the history with its own tokenizer. Writes
``mr_<dataset>_rounds_slots.json`` = ``{"<r>": [{image, turns, masks, target_masks, case_id}, ...]}``.

``--anchor`` also keeps the object each request refers back to (SegLLM's ``[MASK-ENCODE:...]``) as a mask
slot in front of the question, and writes ``mr_<dataset>_rounds_slots_anchor.json``.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re

import numpy as np
from pycocotools import mask as mask_utils

DATASETS = ("refcoco", "refcoco+", "refcocog")
ANCHOR_EXTRA = 100  # slot key offset for a referenced object that no history round answered

_MASK_DECODE = re.compile(r"\[MASK-DECODE:[^\]]*\]")
_MASK_ENCODE = re.compile(r"\[MASK-ENCODE:[^\]]*\]")
_BOX_ENCODE = re.compile(r"\[BOX-ENCODE:[^\]]*\]")
_IMAGE256 = re.compile(r"\[IMAGE256:[^\]]*\]")
_ENCODE_ID = re.compile(r"\[MASK-ENCODE:[^\]]*\|([^|\]]+)\]")


def target_id(gpt_value: str) -> int | None:
    m = re.search(r"\[MASK-DECODE:([^\]]*)\]", gpt_value)
    if not m:
        return None
    ints = [f for f in m.group(1).split(":") if f.strip().lstrip("-").isdigit()]
    return int(ints[-1]) if ints else None


def clean_human(value: str, is_first: bool) -> str:
    value = _BOX_ENCODE.sub("", _MASK_ENCODE.sub("", _IMAGE256.sub("", value))).strip()
    return "<image>\n" + value if is_first else value


def anchor_ids(human_value: str) -> list[int]:
    return [int(x) for x in _ENCODE_ID.findall(human_value) if x.strip().lstrip("-").isdigit()]


def annotation_rle(ann: dict, image: dict) -> list[dict]:
    h, w = image["height"], image["width"]
    seg = ann["segmentation"]
    if isinstance(seg, dict):
        rle = mask_utils.frPyObjects(seg, h, w) if isinstance(seg["counts"], list) else seg
        mask = mask_utils.decode(rle).astype(np.uint8).squeeze()
    elif seg:
        mask = mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(seg, h, w))).astype(np.uint8).squeeze()
    else:
        mask = np.zeros((h, w), dtype=np.uint8)
    rle = mask_utils.encode(np.asfortranarray(mask))
    rle["counts"] = rle["counts"].decode("utf-8")
    return [rle]


def build(conversations: list[dict], anns: dict, images: dict, max_rounds: int, anchor: bool):
    rounds: dict[str, list[dict]] = {}
    stats: collections.Counter = collections.Counter()
    case_id = 0
    for conv in conversations:
        turns = conv["conversations"]
        n_rounds = min(len(turns) // 2, max_rounds)
        gt, tids, image_name = {}, {}, None
        for r in range(n_rounds):
            tid = target_id(turns[2 * r + 1]["value"])
            if tid is None or tid not in anns:
                break
            image = images[anns[tid]["image_id"]]
            gt[r], tids[r] = annotation_rle(anns[tid], image), tid
            image_name = image_name or os.path.basename(image["file_name"])
        else:
            anchor_slots, extra = {}, {}
            if anchor:
                for t in range(1, n_rounds):
                    slots = []
                    for aid in anchor_ids(turns[2 * t]["value"]):
                        prev = [j for j in range(t) if tids[j] == aid]
                        if prev:
                            slots.append(str(prev[-1]))
                            stats["anchor_in_history"] += 1
                        elif aid in anns:
                            extra[str(ANCHOR_EXTRA + t)] = annotation_rle(anns[aid], images[anns[aid]["image_id"]])
                            slots.append(str(ANCHOR_EXTRA + t))
                            stats["anchor_extra_mask"] += 1
                        else:
                            stats["anchor_unresolved"] += 1
                    anchor_slots[t] = slots

            def human(t: int) -> str:
                v = clean_human(turns[2 * t]["value"], t == 0)
                if anchor_slots.get(t):
                    v = "".join("{MASK%s}" % k for k in anchor_slots[t]) + " " + v
                return v

            for r in range(n_rounds):
                history = []
                for t in range(r):
                    history.append({"from": "human", "value": human(t)})
                    history.append({"from": "gpt", "value": _MASK_DECODE.sub("{MASK%d}" % t, turns[2 * t + 1]["value"])})
                history.append({"from": "human", "value": human(r)})
                masks = {str(t): gt[t] for t in range(r)}
                masks.update({k: v for k, v in extra.items() if int(k) - ANCHOR_EXTRA <= r})
                rounds.setdefault(str(r), []).append(
                    {"image": image_name, "turns": history, "masks": masks, "target_masks": gt[r], "case_id": case_id}
                )
                case_id += 1
            continue
        stats["skipped_conversations"] += 1
    return rounds, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segllm-dir", required=True, help="directory with mr_<dataset>_val.json")
    parser.add_argument("--instances", required=True, help="COCO train2014 instances.json (from gRefCOCO)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-rounds", type=int, default=6)
    parser.add_argument("--anchor", action="store_true")
    args = parser.parse_args()

    instances = json.load(open(args.instances))
    anns = {a["id"]: a for a in instances["annotations"]}
    images = {im["id"]: im for im in instances["images"]}
    os.makedirs(args.out_dir, exist_ok=True)
    for ds in DATASETS:
        conversations = json.load(open(os.path.join(args.segllm_dir, f"mr_{ds}_val.json")))
        rounds, stats = build(conversations, anns, images, args.max_rounds, args.anchor)
        out = os.path.join(args.out_dir, f"mr_{ds}_rounds_slots{'_anchor' if args.anchor else ''}.json")
        with open(out, "w") as f:
            json.dump(rounds, f)
        print(f"{ds}: {sum(len(v) for v in rounds.values())} items -> {out} {dict(stats)}")


if __name__ == "__main__":
    main()
