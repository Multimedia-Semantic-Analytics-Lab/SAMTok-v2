# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""ms-swift plugin: read the images of a dataset from keyed TFRecords.

    swift sft ... --custom_register_path modeling/swift/keyed_images.py
    megatron sft ... --custom_register_path modeling/swift/keyed_images.py

The SAMTok-v2 JSONL files (``jobs/data/build_dgc.py``, ``jobs/data/build_honey.py``, ...) store each image as a
key into a keyed TFRecord pool rather than as a file path. ``SAMTOK_IMAGE_GLOBS`` lists the pools, separated by
``,`` (each ``<glob>`` or ``<glob>::<index file>``, see docs/conventions.md). An image reference that is not a key
of any pool is loaded by ms-swift as usual (file path, URL, or bytes).
"""

from __future__ import annotations

import io
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from datalib.image_pool import KeyedImagePool  # noqa: E402

_GLOBS = [g.strip() for g in os.environ.get("SAMTOK_IMAGE_GLOBS", "").split(",") if g.strip()]
_POOL = KeyedImagePool(_GLOBS) if _GLOBS else None


def _install() -> None:
    from swift.template import vision_utils

    if _POOL is None or getattr(vision_utils, "_samtok_keyed_images", False):
        return
    original = vision_utils.load_file

    def load_file(path):
        if isinstance(path, str):
            data = _POOL.read_bytes(path)
            if data is not None:
                return io.BytesIO(data)
        return original(path)

    vision_utils.load_file = load_file
    vision_utils._samtok_keyed_images = True
    # Load the indexes once in the parent so that forked dataloader workers share them.
    _POOL.preload()


_install()
