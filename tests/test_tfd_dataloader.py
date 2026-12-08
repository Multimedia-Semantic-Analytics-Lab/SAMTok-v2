# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end synthetic TFRecord tests for tfd-utils dataloaders (SFT, tokenizer, MOPD)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

try:
    from tfd_utils.pb2 import BytesList, Example, Feature, Features
    from tfd_utils.writer.tf_writer import TFRecordWriter

    HAS_TFD_UTILS = True
except ImportError:
    HAS_TFD_UTILS = False


def _make_example(fields: dict[str, bytes]) -> bytes:
    return Example(
        features=Features(
            feature={k: Feature(bytes_list=BytesList(value=[v])) for k, v in fields.items()}
        )
    ).SerializeToString()


@unittest.skipUnless(HAS_TFD_UTILS, "tfd-utils not installed")
class TfdUtilsDataloaderTest(unittest.TestCase):
    def test_keyed_image_pool_and_mopd_images(self):
        from datalib.image_pool import KeyedImagePool
        from datalib.mopd_images import _cached_pool, open_image

        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (10, 20, 30)).save(buf, format="JPEG")
        jpg_bytes = buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "images_000.tfrecord"
            with TFRecordWriter(str(shard)) as writer:
                writer.write(_make_example({"key": b"sa_1", "jpg": jpg_bytes}))

            pattern = str(Path(tmp) / "*.tfrecord")
            pool = KeyedImagePool([pattern]).preload()
            img = pool.load("sa_1")
            self.assertEqual(img.size, (64, 48))
            self.assertEqual(pool.read_bytes("sa_1"), jpg_bytes)

            _cached_pool.cache_clear()
            local_decoy = Path(tmp) / "decoy.jpg"
            local_decoy.write_bytes(jpg_bytes)
            with patch.dict(os.environ, {"MOPD_IMAGE_GLOBS": json.dumps([pattern]), "SAMTOK_LOCAL_IMAGE_CACHE": ""}):
                resolved = open_image("samtok-key://sa_1")
                self.assertEqual(resolved.size, (64, 48))
                # Missing TFRecord key must fail closed and never fall back to local filesystem reads.
                with self.assertRaises(KeyError):
                    open_image(f"samtok-key://{local_decoy}")

    def test_dense_label_dataset(self):
        try:
            import torch  # noqa: F401
            from pycocotools import mask as mask_utils
        except ImportError:
            self.skipTest("torch or pycocotools not installed")

        from datalib.dense_label import DenseLabelDataset, collate

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (100, 120, 140)).save(buf, format="JPEG")
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[10:40, 15:45] = 1
        rle = mask_utils.encode(np.asfortranarray(mask))
        rle["counts"] = rle["counts"].decode("ascii")
        objects = [{"object_id": 1, "bbox": [15, 10, 45, 40], "segmentation": rle}]

        with tempfile.TemporaryDirectory() as tmp:
            img_shard = Path(tmp) / "img_000.tfrecord"
            obj_shard = Path(tmp) / "obj_000.tfrecord"
            with TFRecordWriter(str(img_shard)) as w:
                w.write(_make_example({"key": b"sa_1", "jpg": buf.getvalue()}))
            with TFRecordWriter(str(obj_shard)) as w:
                w.write(_make_example({"key": b"sa_1", "objects_json": json.dumps(objects).encode()}))

            ds = DenseLabelDataset(str(Path(tmp) / "img_*.tfrecord"), str(Path(tmp) / "obj_*.tfrecord"), image_size=64)
            self.assertEqual(len(ds), 1)
            batch = collate([ds[0]])
            self.assertEqual(tuple(batch["pixel_values"].shape), (1, 3, 64, 64))
            self.assertEqual(tuple(batch["boxes"].shape), (1, 4))
            self.assertEqual(tuple(batch["points"].shape), (1, 1, 2))
