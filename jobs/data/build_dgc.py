# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Build grounded dense caption (DGC) SFT data from dense annotations and the tokenizer.

Inputs are keyed TFRecords (docs/conventions.md): annotations with ``caption``, ``associations_json``
([{"phrase", "obj_ids"}]) and ``objects_json`` ([{"object_id", "segmentation"}]), and the images. Every
referenced mask is encoded to codes, and each image becomes one GCG example (datalib/grounded_caption.py) that
refers to its image by key and records the image size. Writes ``<out>/parts/<annotation shard>.jsonl``;
concatenate the parts into one JSONL for training.

    # SA-1B: annotation and image keys are the same (sa_<n>)
    python -m torch.distributed.run --nproc-per-node=8 jobs/data/build_dgc.py --tokenizer <codec dir> \
        --images '<sa1b images>/*.tfrecord' --annotations '<sa1b annotations>/*.tfrecord' --out <dir>
    # COCO: annotation key coco2017_train2017_<id> -> image key coco_<id>.jpg
    python -m torch.distributed.run --nproc-per-node=8 jobs/data/build_dgc.py --tokenizer <codec dir> \
        --images '<coco images>/*.tfrecord' --annotations '<coco annotations>/*.tfrecord' \
        --image-key 'coco_{id}.jpg' --out <dir>

Images of the evaluation benchmarks (datalib/exclusions/) are left out by default. Each set may be given as
``'<glob>::<index>'``. Each process handles every world_size-th annotation shard; finished shards are skipped on
rerun.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from pycocotools import mask as mask_utils
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from datalib.grounded_caption import build_example, referenced_objects  # noqa: E402
from datalib.image_pool import KeyedImagePool  # noqa: E402
from datalib.tfrecords import ForkSafeReader  # noqa: E402

EXCLUSIONS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "datalib", "exclusions"))


def feature_bytes(record, name: str):
    if record is None or name not in record.features.feature:
        return None
    values = record.features.feature[name].bytes_list.value
    return values[0] if values else None


def image_key(fmt: str, key: str) -> str:
    """``fmt`` with ``{key}`` (the annotation key) and ``{id}`` (its last ``_``-separated part)."""
    return fmt.format(key=key, id=key.rsplit("_", 1)[-1])


def is_excluded(key: str, key_format: str, exclude: set[str]) -> bool:
    """Return True if ``key`` or its formatted image key (with or without extension/prefix) is in ``exclude``."""
    if not exclude:
        return False
    candidates: set[str] = set()
    for ref in (key, image_key(key_format, key)):
        base = os.path.basename(ref)
        stem = os.path.splitext(base)[0]
        candidates.update((ref, base, stem, stem.rsplit("_", 1)[-1]))
    return bool(candidates & exclude)


class AnnotationShard(Dataset):
    def __init__(self, keys: list[str], annotations: ForkSafeReader, images: KeyedImagePool, key_format: str, max_masks: int):
        self.keys, self.annotations, self.images = keys, annotations, images
        self.key_format, self.max_masks = key_format, max_masks

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, i: int):
        key = self.keys[i]
        ann = self.annotations.get_record(key)
        caption = (feature_bytes(ann, "caption") or b"").decode("utf-8", "replace")
        associations = json.loads(feature_bytes(ann, "associations_json") or b"[]")
        objects = {o["object_id"]: o for o in json.loads(feature_bytes(ann, "objects_json") or b"[]")}
        ids = referenced_objects(associations, set(objects), self.max_masks)
        if not ids:
            return None
        ref = image_key(self.key_format, key)
        try:
            image = self.images.load(ref)
        except Exception:  # noqa: BLE001 - missing image
            return None
        masks = []
        for oid in ids:
            seg = dict(objects[oid]["segmentation"])
            if isinstance(seg["counts"], str):
                seg["counts"] = seg["counts"].encode("ascii")
            masks.append(mask_utils.decode(seg).astype(np.uint8))
        pixels = np.array(image.resize((1024, 1024)))
        return {
            "key": key, "image": ref, "caption": caption, "associations": associations, "ids": ids,
            "size": list(image.size), "pixel_values": torch.from_numpy(pixels).permute(2, 0, 1).contiguous(),
            "masks": torch.from_numpy(np.stack(masks)).bool(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, help="tokenizer checkpoint dir (config.json + model.safetensors)")
    parser.add_argument("--sam2-checkpoint", default=os.environ.get("SAM2_CKPT_PATH"), help="sam2.1_hiera_large.pt")
    parser.add_argument("--images", required=True, help="image TFRecords")
    parser.add_argument("--annotations", required=True, help="dense-annotation TFRecords")
    parser.add_argument("--image-key", default="{key}", help="image key of an annotation key ({key}, {id})")
    parser.add_argument("--out", required=True)
    parser.add_argument("--exclude-keys", action="append", default=[],
                        help="extra file of annotation keys, image keys or ids to leave out (repeatable)")
    parser.add_argument("--no-default-exclusions", action="store_true",
                        help="do not leave out the benchmark images listed in datalib/exclusions/")
    parser.add_argument("--max-masks-per-image", type=int, default=64)
    parser.add_argument("--max-images-per-shard", type=int, default=0, help="0 = all; for quick runs and subsets")
    parser.add_argument("--first-shards", type=int, default=0, help="only the first N annotation shards (0 = all)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=6)
    args = parser.parse_args()

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    lists = list(args.exclude_keys)
    if not args.no_default_exclusions:
        lists += sorted(glob.glob(os.path.join(EXCLUSIONS, "*.txt")))
    exclude = {key for path in lists for key in open(path).read().split()}
    print(f"[rank {rank}] leaving out {len(exclude)} benchmark keys from {len(lists)} lists", flush=True)

    from modeling.tokenizer import RegionTokenizer

    tokenizer = RegionTokenizer.load(args.tokenizer, args.sam2_checkpoint).cuda().eval()
    codebook_size = tokenizer.config.codebook_size
    annotations = ForkSafeReader(args.annotations)
    images = KeyedImagePool([args.images]).preload()

    os.makedirs(f"{args.out}/parts", exist_ok=True)
    shards = list(annotations.keys_by_file().items())
    shards = shards[: args.first_shards or len(shards)][rank::world]
    for shard, keys in shards:
        part = f"{args.out}/parts/{os.path.basename(shard)}.jsonl"
        if os.path.exists(part):
            continue
        keys = [k for k in sorted(keys) if not is_excluded(k, args.image_key, exclude)]
        if args.max_images_per_shard:
            keys = keys[: args.max_images_per_shard]
        loader = DataLoader(
            AnnotationShard(keys, annotations, images, args.image_key, args.max_masks_per_image),
            batch_size=args.batch_size, num_workers=args.num_workers,
            collate_fn=lambda items: [it for it in items if it is not None],
        )
        written = 0
        with open(part + ".tmp", "w") as f:
            for items in loader:
                if not items:
                    continue
                codes = tokenizer.encode(
                    torch.stack([it["pixel_values"] for it in items]).cuda(), [it["masks"].cuda() for it in items]
                ).tolist()
                for it in items:
                    per_image, codes = codes[: len(it["ids"])], codes[len(it["ids"]) :]
                    example = build_example(it["key"], it["caption"], it["associations"], dict(zip(it["ids"], per_image)),
                                            it["image"], codebook_size)
                    if example is None:
                        continue
                    example["image_sizes"] = [it["size"]]
                    f.write(json.dumps(example, ensure_ascii=False) + "\n")
                    written += 1
        os.replace(part + ".tmp", part)
        print(f"[rank {rank}] {os.path.basename(shard)}: {written} examples", flush=True)


if __name__ == "__main__":
    main()
