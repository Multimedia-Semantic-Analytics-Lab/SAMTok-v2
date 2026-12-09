# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Unified MLLM + RegionTokenizer inference runner for SAMTok-v2 evaluation.

Loads any SAMTok-v2 Hugging Face repository ID (e.g. ``MSALabPKU/SAMTok-v2-4B``) or local
checkpoint directory together with ``RegionTokenizer`` (default: ``MSALabPKU/SAMTok-v2-Tokenizer``).
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
from PIL import Image

from datalib.mask_tokens import codes_to_text
from modeling.eval.masks import extract_mask_codes, parse_answer_part

DEFAULT_CODEC_ID = "MSALabPKU/SAMTok-v2-Tokenizer"
DEFAULT_MAX_PIXELS = 2048 * 32 * 32  # 2,097,152 px (2,048 visual tokens after 2x2 merge)
DEFAULT_MIN_PIXELS = 64 * 32 * 32  # 65,536 px, the minimum in the released processor_config.json


class SamtokEvalRunner:
    """Inference wrapper pairing a SAMTok-v2 MLLM with the frozen ``RegionTokenizer``."""

    def __init__(
        self,
        model_path: str,
        codec_path: str = DEFAULT_CODEC_ID,
        *,
        adapter_path: str | None = None,
        sam2_checkpoint: str | None = None,
        device: str = "cuda:0",
        device_map: str | None = None,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        seg_think: str = "open",
    ):
        if seg_think not in ("off", "open", "full"):
            raise ValueError(f"seg_think must be 'off', 'open', or 'full', got {seg_think!r}")
        self.model_path = model_path
        self.codec_path = codec_path
        self.adapter_path = adapter_path
        self.sam2_checkpoint = sam2_checkpoint
        self.device = device
        self.device_map = device_map
        self.max_pixels = int(max_pixels)
        self.min_pixels = int(min_pixels)
        self.seg_think = seg_think

        self.model: Any = None
        self.processor: Any = None
        self.codec: Any = None
        self.codebook_size: int = 2048
        self.codebook_depth: int = 2
        self._base_template: str = ""
        self._seg_template: str | None = None

    def load(self) -> "SamtokEvalRunner":
        """Load the MLLM, processor, and RegionTokenizer onto the target device."""
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from modeling.mopd.prompt_protocol import segmentation_template, stock_template
        from modeling.tokenizer import RegionTokenizer

        load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
        if self.device_map:
            load_kwargs["device_map"] = self.device_map

        is_adapter = self.adapter_path is not None or (
            os.path.isdir(self.model_path)
            and os.path.isfile(os.path.join(self.model_path, "adapter_config.json"))
        )
        if is_adapter and self.adapter_path is None:
            raise ValueError(
                f"{self.model_path} is a LoRA adapter directory; pass base model via --model and adapter via --adapter"
            )

        model = AutoModelForImageTextToText.from_pretrained(self.model_path, **load_kwargs)
        if self.adapter_path:
            from peft import PeftModel  # type: ignore[import-not-found]

            model = PeftModel.from_pretrained(model, self.adapter_path).merge_and_unload()

        model.config.use_cache = True
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = True
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.use_cache = True

        self.model = model.eval() if self.device_map else model.to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.processor.tokenizer.padding_side = "left"

        self._base_template = self.processor.chat_template or self.processor.tokenizer.chat_template
        if self.seg_think == "open":
            try:
                self._seg_template = segmentation_template(self._base_template, student_protocol="v2")
            except ValueError:
                self._seg_template = None
        else:
            # The released templates force an open <think> on segmentation prompts; "off" and "full" need the
            # stock template so that enable_thinking takes effect.
            self._seg_template = stock_template(self._base_template)

        codec = RegionTokenizer.load(self.codec_path, sam2_checkpoint=self.sam2_checkpoint)
        self.codec = codec.to(self.device).eval()
        self.codebook_size = int(self.codec.config.codebook_size)
        self.codebook_depth = int(self.codec.config.codebook_depth)
        return self

    def _render_prompt(self, messages: list[dict[str, Any]], *, is_seg: bool) -> str:
        if is_seg and self.seg_think == "open":
            if self._seg_template is not None:
                tagged = [dict(m, samtok_seg=True) for m in messages]
                return self.processor.apply_chat_template(
                    tagged,
                    tokenize=False,
                    add_generation_prompt=True,
                    chat_template=self._seg_template,
                    enable_thinking=True,
                )
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            return text[:-1] if text.endswith("<think>\n") else text

        enable_thinking = is_seg and self.seg_think == "full"
        template = {"chat_template": self._seg_template} if is_seg and self._seg_template else {}
        try:
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                **template,
            )
        except TypeError:
            return self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate_batch(
        self,
        messages_list: Sequence[list[dict[str, Any]]],
        *,
        max_new_tokens: int = 128,
        is_seg: bool = False,
    ) -> list[str]:
        """Run batched greedy generation for multimodal chat conversations."""
        import torch

        self.processor.tokenizer.padding_side = "left"
        texts = [self._render_prompt(m, is_seg=is_seg) for m in messages_list]
        images = [
            part["image"]
            for msgs in messages_list
            for msg in msgs
            for part in msg["content"]
            if isinstance(part, dict) and part.get("type") == "image"
        ]
        inputs = self.processor(
            text=texts,
            images=images if images else None,
            padding=True,
            return_tensors="pt",
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        ).to(self.model.device)
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=int(max_new_tokens), do_sample=False
            )
        trimmed = generated[:, inputs["input_ids"].shape[1] :]
        texts = self.processor.batch_decode(
            trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        return [t.split("<|im_end|>")[0] for t in texts]

    def generate_single_turn(
        self,
        images: Sequence[Image.Image],
        questions: Sequence[str],
        *,
        max_new_tokens: int = 128,
        is_seg: bool = False,
    ) -> list[str]:
        messages_list = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im},
                        {"type": "text", "text": q},
                    ],
                }
            ]
            for im, q in zip(images, questions)
        ]
        return self.generate_batch(messages_list, max_new_tokens=max_new_tokens, is_seg=is_seg)

    def encode_masks(self, image: Image.Image, masks: Sequence[np.ndarray]) -> list[str]:
        """Encode binary ``(H, W)`` masks at original resolution into ``<|mt_start|>...<|mt_end|>`` strings."""
        import torch

        from modeling.tokenizer.helpers import codec_pixels

        if not masks:
            return []
        pixels = codec_pixels(image, self.device)
        mask_tensor = torch.from_numpy(np.stack([np.asarray(m, dtype=bool) for m in masks])).to(
            self.device
        )
        codes = self.codec.encode(pixels, [mask_tensor]).cpu().tolist()
        return [codes_to_text(c, codebook_size=self.codebook_size) for c in codes]

    def decode_codes(self, image: Image.Image, codes: Sequence[Sequence[int]]) -> np.ndarray:
        """Decode RVQ code groups into ``(N, H, W)`` uint8 binary masks at original image resolution."""
        import torch

        from modeling.tokenizer.helpers import codec_pixels

        ori_w, ori_h = image.size
        if not codes:
            return np.zeros((0, ori_h, ori_w), dtype=np.uint8)
        pixels = codec_pixels(image, self.device)
        code_tensor = torch.tensor(codes, dtype=torch.long, device=self.device).clamp_min(0)
        chunks = []
        # Decode in chunks of 16 to stay within SAM2 attention grid limits.
        for start in range(0, code_tensor.shape[0], 16):
            batch_codes = code_tensor[start : start + 16]
            chunks.append(self.codec.decode(pixels, [batch_codes], output_size=(ori_h, ori_w))[0])
        return (torch.cat(chunks, dim=0) > 0).cpu().numpy().astype(np.uint8)

    def decode_segmentation_text(
        self,
        text: str,
        image: Image.Image,
        *,
        single: bool = False,
        think: bool = False,
    ) -> np.ndarray:
        """Parse mask tokens from ``text`` and decode into a single ``(H, W)`` union binary mask."""
        ori_w, ori_h = image.size
        answer = parse_answer_part(text, think=think)
        codes = extract_mask_codes(
            answer,
            codebook_size=self.codebook_size,
            codebook_depth=self.codebook_depth,
            single=single,
        )
        if not codes:
            return np.zeros((ori_h, ori_w), dtype=np.uint8)
        masks = self.decode_codes(image, codes)
        return (masks.sum(axis=0) > 0).astype(np.uint8)
