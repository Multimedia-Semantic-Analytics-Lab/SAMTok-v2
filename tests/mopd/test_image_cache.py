# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Verify byte-preserving local image caching backed by tfd-utils keyed reads."""

import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from datalib import mopd_images


class ImageCacheTest(unittest.TestCase):
    def test_original_bytes_are_preserved_and_cache_hit_skips_remote_read(self):
        buffer = io.BytesIO()
        Image.new("RGB", (3, 2), (12, 34, 56)).save(buffer, format="PNG")
        original = buffer.getvalue()
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ, {"SAMTOK_LOCAL_IMAGE_CACHE": temp, "SAMTOK_PRIOR_IMAGE_CACHES": ""}
        ):
            with patch.object(mopd_images, "read_keyed_bytes", return_value=original) as remote:
                first = mopd_images.open_cached_keyed_image("samtok-key://coco_example")
                second = mopd_images.open_cached_keyed_image("samtok-key://coco_example")
                self.assertEqual(first.tobytes(), second.tobytes())
                remote.assert_called_once_with("coco_example")
            path = Path(temp) / (hashlib.sha256(b"coco_example").hexdigest() + ".img")
            self.assertEqual(path.read_bytes(), original)
