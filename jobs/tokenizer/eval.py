# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Mask IoU of tokenizer checkpoints under each prompt combination.

For a fixed random set of images (seed 0) every object is encoded from the given prompts (m = mask, b = box,
p = point; e.g. ``mb`` = mask and box), quantized, and decoded; the predicted mask (logit > 0) is compared
with the ground truth at the original resolution. Reports the mean IoU over objects per prompt combination.

    python jobs/tokenizer/eval.py --config jobs/tokenizer/t2d2k2048.yaml --checkpoint <run>/step_20000 \
        --sam2-checkpoint sam2.1_hiera_large.pt [--watch <run>]

``--watch <run>`` evaluates every new ``step_*`` checkpoint of a run as it appears and appends the results
to ``<run>/eval.jsonl`` (shown by jobs/board).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
import time

import torch
import torch.nn.functional as F
import yaml
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from datalib.dense_label import DenseLabelDataset, collate  # noqa: E402
from modeling.tokenizer import RegionTokenizer  # noqa: E402

LETTERS = {"m": "mask", "b": "box", "p": "point"}


@torch.no_grad()
def evaluate(model: RegionTokenizer, loader: DataLoader, modes: list[str]) -> dict[str, float]:
    sums = {mode: [0.0, 0] for mode in modes}
    for batch in loader:
        pixel_values = batch["pixel_values"].cuda()
        masks = [m.cuda() for m in batch["masks"]]
        for mode in modes:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    pixel_values=pixel_values, gt_masks=masks, gt_boxes=batch["boxes"].cuda(),
                    points=batch["points"].cuda(), point_labels=batch["point_labels"].cuda(),
                    prompts={k: (letter in mode) for letter, k in LETTERS.items()}, freeze_codebook=True,
                )
            pred = out.pred_masks > 0
            i = 0
            for image_masks in masks:
                for gt in image_masks:
                    p = F.interpolate(pred[i][None, None].float(), size=gt.shape, mode="nearest")[0, 0].bool()
                    union = (p | gt).sum().item()
                    if union:
                        sums[mode][0] += (p & gt).sum().item() / union
                        sums[mode][1] += 1
                    i += 1
    return {mode: s / max(n, 1) for mode, (s, n) in sums.items()}


def load_config(path: str, overrides: list[str]):
    cfg = OmegaConf.load(path)
    for item in overrides:
        key, value = item.split("=", 1)
        OmegaConf.update(cfg, key, yaml.safe_load(value), merge=True)
    return cfg


def step_of(path: str) -> int:
    m = re.search(r"step_(\d+)$", os.path.normpath(path))
    return int(m.group(1)) if m else -1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="training config (its first dataset is evaluated)")
    parser.add_argument("--checkpoint", action="append", default=[], help="checkpoint dir (repeatable)")
    parser.add_argument("--watch", default=None, help="run dir whose new step_* checkpoints are evaluated")
    parser.add_argument("--sam2-checkpoint", default=os.environ.get("SAM2_CKPT_PATH"))
    parser.add_argument("--images", type=int, default=500)
    parser.add_argument("--modes", default="m,b,p,mb,mp")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--poll", type=int, default=300, help="seconds between checks with --watch")
    parser.add_argument("--out", default=None, help="append the --checkpoint results to this JSONL")
    parser.add_argument("--step", type=int, default=None, help="step to record for --checkpoint (default: from step_<N>)")
    args, overrides = parser.parse_known_args()

    cfg = load_config(args.config, overrides)
    d = cfg.data.datasets[0]
    objects = list(d.object_tfrecord_glob) if OmegaConf.is_list(d.object_tfrecord_glob) else d.object_tfrecord_glob
    random.seed(0)  # object sampling inside the dataset
    ds = DenseLabelDataset(d.image_tfrecord_glob, objects, cfg.data.image_size, d.get("min_mask_area", 100),
                           d.get("max_objects_per_image", 8))
    subset = Subset(ds, random.Random(0).sample(range(len(ds)), min(args.images, len(ds))))
    loader = DataLoader(subset, batch_size=args.batch_size, num_workers=0, collate_fn=collate)
    modes = [m for m in args.modes.split(",") if m]

    def run(ckpt: str, step: int) -> dict:
        random.seed(0)
        model = RegionTokenizer.load(ckpt, args.sam2_checkpoint).cuda().eval()
        result = {"step": step, "checkpoint": ckpt} | {f"iou_{m}": v for m, v in evaluate(model, loader, modes).items()}
        print(json.dumps(result), flush=True)
        return result

    for ckpt in args.checkpoint:
        result = run(ckpt, args.step if args.step is not None else step_of(ckpt))
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(result) + "\n")
    if args.watch:
        out = os.path.join(args.watch, "eval.jsonl")
        done = set()
        if os.path.exists(out):
            done = {json.loads(line)["step"] for line in open(out) if line.strip()}
        while True:
            for ckpt in sorted(glob.glob(os.path.join(args.watch, "step_*")), key=step_of):
                if step_of(ckpt) in done or not os.path.isfile(os.path.join(ckpt, "model.safetensors")):
                    continue
                time.sleep(30)  # let the save finish
                result = run(ckpt, step_of(ckpt))
                with open(out, "a") as f:
                    f.write(json.dumps(result) + "\n")
                done.add(result["step"])
            time.sleep(args.poll)


if __name__ == "__main__":
    main()
