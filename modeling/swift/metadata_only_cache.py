# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""ms-swift plugin: metadata-only fast path for ``swift export --to_cached_dataset true``.

Cached-dataset export only stores ``[messages, images, lengths]``; ``pixel_values`` are discarded. When
``SAMTOK_METADATA_ONLY_CACHE=1``, this plugin skips JPEG pixel decoding and resizing while computing bit-identical
token lengths from image headers and ``qwen_vl_utils.vision_process.smart_resize`` arithmetic.

Never enable this plugin during training (where real pixel values are required).
"""

from __future__ import annotations

import os


def _install() -> None:
    if os.environ.get("SAMTOK_METADATA_ONLY_CACHE") != "1":
        return
    import qwen_vl_utils
    from PIL import Image
    from qwen_vl_utils import vision_process as vp

    if getattr(vp, "_samtok_metadata_only_patched", False):
        return

    def metadata_fetch_image(ele, image_patch_size: int = 14):
        img = ele.get("image", ele.get("image_url"))
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        pf = int(image_patch_size * vp.SPATIAL_MERGE_SIZE)
        w, h = img.size
        if "resized_height" in ele and "resized_width" in ele:
            rh, rw = vp.smart_resize(ele["resized_height"], ele["resized_width"], factor=pf)
        else:
            rh, rw = vp.smart_resize(
                h,
                w,
                factor=pf,
                min_pixels=ele.get("min_pixels", vp.IMAGE_MIN_TOKEN_NUM * pf**2),
                max_pixels=ele.get("max_pixels", vp.IMAGE_MAX_TOKEN_NUM * pf**2),
            )
        return Image.new("RGB", (rw, rh))

    vp.fetch_image = metadata_fetch_image
    qwen_vl_utils.fetch_image = metadata_fetch_image
    vp._samtok_metadata_only_patched = True

    import torch
    from transformers.feature_extraction_utils import BatchFeature

    def _patch_preprocess(cls) -> None:
        if getattr(cls, "_samtok_metadata_only_patched", False):
            return
        orig = cls.preprocess

        def metadata_preprocess(self, images=None, *args, **kwargs):
            if images is None or kwargs.get("videos") is not None:
                return orig(self, images, *args, **kwargs)
            if not isinstance(images, (list, tuple)):
                images = [images]
            patch = self.patch_size
            grids = [[1, im.size[1] // patch, im.size[0] // patch] for im in images]
            return BatchFeature(
                data={
                    "pixel_values": torch.zeros(1),
                    "image_grid_thw": torch.tensor(grids),
                }
            )

        cls.preprocess = metadata_preprocess
        cls._samtok_metadata_only_patched = True

    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    _patch_preprocess(Qwen2VLImageProcessor)
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast

        _patch_preprocess(Qwen2VLImageProcessorFast)
    except ImportError:
        pass

    print("[metadata_only_cache] installed: header-only smart_resize length computation", flush=True)


_install()
