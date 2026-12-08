# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Images with dense object masks, read from keyed TFRecords with `tfd-utils`.

Two sets of TFRecords share a ``key`` feature per image:

* images: feature ``jpg`` (or ``image``) with the encoded image;
* objects: feature ``objects_json``, a JSON list of ``{"bbox": [x1, y1, x2, y2], "segmentation": <COCO RLE>}``
  in image pixels. Several object globs may be given (e.g. one per annotation job); their keys must be
  disjoint.

Each set is ``"<glob>"`` or ``"<glob>::<index file>"`` (see datalib/tfrecords.py).

Each sample is one image (resized to a square) with up to ``max_objects_per_image`` random objects, each
with its mask, normalized box and mask-centroid point.
"""

from __future__ import annotations

import io
import json
import logging
import random
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from tfd_utils import TFRecordRandomAccess
from torch.utils.data import Dataset

from datalib.tfrecords import open_tfrecords

logger = logging.getLogger(__name__)


def _read_bytes(reader: TFRecordRandomAccess, key: str, *names: str) -> Optional[bytes]:
    example = reader.get_record(key)
    if example is None:
        return None
    features = example.features.feature
    for name in names:
        if name in features and features[name].bytes_list.value:
            return features[name].bytes_list.value[0]
    return None


class DenseLabelDataset(Dataset):
    def __init__(
        self,
        image_tfrecord_glob: str,
        object_tfrecord_glob: str | Sequence[str],
        image_size: int = 1024,
        min_mask_area: int = 100,
        max_objects_per_image: int = 8,
    ):
        self.image_size = image_size
        self.min_mask_area = min_mask_area
        self.max_objects_per_image = max_objects_per_image
        self.image_reader = open_tfrecords(image_tfrecord_glob)
        globs = [object_tfrecord_glob] if isinstance(object_tfrecord_glob, str) else list(object_tfrecord_glob)
        self.object_readers = [open_tfrecords(g) for g in globs]
        image_keys = set(self.image_reader.get_keys())
        self._reader_of: dict[str, int] = {}
        for i, reader in enumerate(self.object_readers):
            for key in set(reader.get_keys()) & image_keys:
                self._reader_of[key] = i
        self.keys = sorted(self._reader_of)
        if not self.keys:
            raise ValueError("no keys shared by the image and object TFRecords")
        logger.info("DenseLabelDataset: %d images", len(self.keys))

    def __len__(self) -> int:
        return len(self.keys)

    def _decode_object(self, obj: dict, h: int, w: int) -> Optional[dict]:
        seg = obj.get("segmentation")
        bbox = obj.get("bbox")
        if not isinstance(seg, dict) or "counts" not in seg or bbox is None or len(bbox) != 4:
            return None
        if isinstance(seg["counts"], list):
            seg = mask_utils.frPyObjects(seg, h, w)
        mask = mask_utils.decode(seg).astype(np.uint8).squeeze()
        if mask.ndim != 2 or mask.sum() < self.min_mask_area:
            return None
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if x2 <= x1 or y2 <= y1:  # xywh
            x2, y2 = x1 + x2, y1 + y2
        x1, x2 = (min(max(v / w, 0.0), 1.0) for v in (x1, x2))
        y1, y2 = (min(max(v / h, 0.0), 1.0) for v in (y1, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        ys, xs = np.nonzero(mask)
        centroid = [min(max(xs.mean() / w, 0.0), 1.0), min(max(ys.mean() / h, 0.0), 1.0)]
        return {
            "mask": torch.from_numpy(mask).bool(),
            "box": torch.tensor([x1, y1, x2, y2], dtype=torch.float32),
            "point": torch.tensor([centroid], dtype=torch.float32),
        }

    def _load(self, key: str) -> Optional[dict]:
        jpg = _read_bytes(self.image_reader, key, "jpg", "image")
        objects_json = _read_bytes(self.object_readers[self._reader_of[key]], key, "objects_json")
        if jpg is None or objects_json is None:
            return None
        image = Image.open(io.BytesIO(jpg)).convert("RGB")
        w, h = image.size
        objects = json.loads(objects_json)
        random.shuffle(objects)
        decoded = []
        for obj in objects:
            if len(decoded) == self.max_objects_per_image:
                break
            if (d := self._decode_object(obj, h, w)) is not None:
                decoded.append(d)
        if not decoded:
            return None
        image = image.resize((self.image_size, self.image_size))
        return {
            "pixel_values": torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous(),
            "masks": torch.stack([d["mask"] for d in decoded]),
            "boxes": torch.stack([d["box"] for d in decoded]),
            "points": torch.stack([d["point"] for d in decoded]),
        }

    def __getitem__(self, index: int) -> dict:
        # Unreadable images or images without a valid object are replaced by a random other image.
        for _ in range(1000):
            try:
                sample = self._load(self.keys[index])
            except Exception as e:  # noqa: BLE001 - corrupt records are skipped
                logger.debug("skipping %s: %s", self.keys[index], e)
                sample = None
            if sample is not None:
                return sample
            index = random.randrange(len(self))
        raise RuntimeError("no valid sample found after 1000 tries")


def collate(samples: list[dict]) -> dict:
    """Stack images; concatenate the regions of all images (masks stay per image, they differ in size)."""
    points = torch.cat([s["points"] for s in samples])
    return {
        "pixel_values": torch.stack([s["pixel_values"] for s in samples]),
        "masks": [s["masks"] for s in samples],
        "boxes": torch.cat([s["boxes"] for s in samples]),
        "points": points,
        "point_labels": torch.ones(points.shape[:2], dtype=torch.long),
    }
