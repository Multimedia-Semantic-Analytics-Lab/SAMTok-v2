# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""SAM2 backbone with a region prompt encoder (encode side) and code injection into the mask decoder (decode side).

Encode: region queries cross-attend to the image features together with the region's prompts — a dense
mask prompt and sparse box / point prompts, each replaced by a learned "absent" token when missing — and
come out as ``num_region_tokens`` embeddings.

Decode: the (quantized) region embeddings are appended to the sparse prompt embeddings of SAM2's mask
decoder through a forward pre-hook, so SAM2 predicts the mask from the codes alone.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


class SAM2v3Config(PretrainedConfig):
    model_type = "sam2v3"
    base_config_key = "sam2_config"

    def __init__(
        self,
        config_file: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        ckpt_path: Optional[str] = None,
        num_region_tokens: int = 2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.config_file = config_file
        self.ckpt_path = ckpt_path
        self.num_region_tokens = num_region_tokens


class MaskEncoder(nn.Module):
    """Learnable region queries that attend to image features + prompts through a SAM2 TwoWayTransformer."""

    def __init__(self, *, transformer_dim: int, transformer: nn.Module, num_mask_tokens: int):
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer
        self.mask_tokens = nn.Embedding(num_mask_tokens, transformer_dim)
        self.num_mask_tokens = num_mask_tokens
        # Kept for checkpoint compatibility; region queries attend to each other freely.
        self.register_buffer("attn_mask", torch.zeros(num_mask_tokens, num_mask_tokens, dtype=torch.bool))

    def forward(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings):
        queries = self.mask_tokens.weight.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((queries, sparse_prompt_embeddings), dim=1)
        src = image_embeddings + dense_prompt_embeddings
        pos_src = torch.repeat_interleave(image_pe, tokens.shape[0], dim=0)
        hs, _ = self.transformer(src, pos_src, tokens)
        return hs[:, : self.num_mask_tokens]


class SAM2v3Wrapper(PreTrainedModel):
    config_class = SAM2v3Config
    base_model_prefix = "sam2v3"

    def __init__(self, config: SAM2v3Config):
        super().__init__(config)
        try:
            from sam2.build_sam import build_sam2
            from sam2.modeling.sam.transformer import TwoWayTransformer
        except ImportError:
            sam2_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "third_parts", "sam2"))
            if os.path.isdir(sam2_root) and sam2_root not in sys.path:
                sys.path.insert(0, sam2_root)
            from sam2.build_sam import build_sam2
            from sam2.modeling.sam.transformer import TwoWayTransformer

        self.sam2_model = build_sam2(
            config.config_file, ckpt_path=config.ckpt_path, device="cpu", mode="train", apply_postprocessing=False
        )
        self.sam2_model.pred_obj_scores = False
        self.hidden_dim = self.sam2_model.hidden_dim
        self.sam2_model.sam_mask_encoder = MaskEncoder(
            transformer=TwoWayTransformer(depth=2, embedding_dim=self.hidden_dim, mlp_dim=2048, num_heads=8),
            transformer_dim=self.hidden_dim,
            num_mask_tokens=config.num_region_tokens,
        )

        # Additive type embeddings of the sparse prompt groups (0 = box, 1 = point, 2 = text) and the
        # learned placeholders used when a group is absent. Text prompts are not used; the text group
        # always carries its absent token, as in the released codec.
        self.modality_embed = nn.Embedding(3, self.hidden_dim)
        self.absent_box_token = nn.Parameter(torch.randn(1, 1, self.hidden_dim) * 0.02)
        self.absent_point_token = nn.Parameter(torch.randn(1, 1, self.hidden_dim) * 0.02)
        self.absent_text_token = nn.Parameter(torch.randn(1, 1, self.hidden_dim) * 0.02)

        self._injected_embed: list[Optional[torch.Tensor]] = [None]
        self.sam2_model.sam_mask_decoder.register_forward_pre_hook(self._inject_hook, with_kwargs=True)

    def _inject_hook(self, module, args, kwargs):
        embed = self._injected_embed[0]
        if embed is None:
            return None
        self._injected_embed[0] = None
        args = list(args)
        if len(args) > 2 and args[2] is not None:
            args[2] = torch.cat([args[2], embed], dim=1)
        else:
            kwargs["sparse_prompt_embeddings"] = torch.cat([kwargs["sparse_prompt_embeddings"], embed], dim=1)
        return tuple(args), kwargs

    def preprocess_image(self, image: torch.Tensor) -> torch.Tensor:
        """uint8 (3, H, W) -> ImageNet-normalized float."""
        image = image / 255.0
        mean = torch.tensor(IMAGE_MEAN, dtype=image.dtype, device=image.device)[:, None, None]
        std = torch.tensor(IMAGE_STD, dtype=image.dtype, device=image.device)[:, None, None]
        return (image - mean) / std

    def get_sam2_embeddings(self, images: torch.Tensor) -> dict:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feats = self.sam2_model.forward_image(images)
        _, vision_feats, vision_pos_embeds, feat_sizes = self.sam2_model._prepare_backbone_features(feats)
        return {"current_vision_feats": vision_feats, "current_vision_pos_embeds": vision_pos_embeds, "feat_sizes": feat_sizes}

    def _low_res_feature(self, sam_states: dict) -> torch.Tensor:
        b = sam_states["current_vision_feats"][-1].size(1)
        h, w = sam_states["feat_sizes"][-1]
        feat = sam_states["current_vision_feats"][-1] + self.sam2_model.no_mem_embed
        return feat.permute(1, 2, 0).view(b, self.hidden_dim, h, w)

    def _sparse_prompts(self, boxes, boxes_valid, points, point_labels, resolution):
        """SAM2 prompt-encoder embeddings of box corners and points, with absent rows replaced."""
        n = boxes.shape[0]
        if points is None:
            point_coords = boxes.new_zeros(n, 1, 2)
            labels = torch.full((n, 1), -1, dtype=torch.int, device=boxes.device)
        else:
            point_coords, labels = points * resolution, point_labels.to(torch.int)
        sparse, _ = self.sam2_model.sam_prompt_encoder(points=(point_coords, labels), boxes=boxes * resolution, masks=None)
        n_point = labels.shape[1]
        sparse_point, sparse_box = sparse[:, :n_point], sparse[:, n_point:]

        absent_box = self.absent_box_token.expand(n, 2, -1).to(sparse_box.dtype)
        sparse_box = torch.where(boxes_valid.view(n, 1, 1), sparse_box, absent_box)
        absent_point = self.absent_point_token.expand(n, n_point, -1).to(sparse_point.dtype)
        has_point = torch.zeros(n, dtype=torch.bool, device=boxes.device) if points is None else (point_labels == 1).any(1)
        sparse_point = torch.where(has_point.view(n, 1, 1), sparse_point, absent_point)
        return sparse_box, sparse_point

    def mask_prompts(self, masks: list[torch.Tensor]) -> torch.Tensor:
        """Per-image (N_i, H_i, W_i) masks -> (N, 1, h, w) dense prompts at the prompt encoder's input size."""
        size = self.sam2_model.sam_prompt_encoder.mask_input_size
        return torch.cat(
            [F.interpolate(m.unsqueeze(1).float(), size=size, mode="bilinear", align_corners=False, antialias=True) for m in masks]
        )

    def encode_region_inputs(
        self,
        sam_states: dict,
        mask_prompts: Optional[torch.Tensor],
        boxes: torch.Tensor,
        boxes_valid: torch.Tensor,
        points: Optional[torch.Tensor] = None,
        point_labels: Optional[torch.Tensor] = None,
        resolution: int = 1024,
    ) -> torch.Tensor:
        """Region embeddings (N, num_region_tokens, C) for N regions.

        ``sam_states`` holds one image per region. ``mask_prompts`` is (N, 1, h, w) from :meth:`mask_prompts`
        or None, ``boxes`` (N, 4) normalized xyxy with ``boxes_valid`` (N,), ``points`` (N, P, 2) normalized
        xy with ``point_labels`` (N, P), 1 = real point.
        """
        n = boxes.shape[0]
        sparse_box, sparse_point = self._sparse_prompts(boxes, boxes_valid, points, point_labels, resolution)
        sparse_text = self.absent_text_token.expand(n, 1, -1)
        sparse = torch.cat(
            [
                sparse_box + self.modality_embed.weight[0],
                sparse_point + self.modality_embed.weight[1],
                sparse_text + self.modality_embed.weight[2],
            ],
            dim=1,
        )

        prompt_encoder = self.sam2_model.sam_prompt_encoder
        if mask_prompts is None:
            _, dense = prompt_encoder(points=None, boxes=None, masks=None)
            dense = dense.expand(n, -1, -1, -1)
        else:
            _, dense = prompt_encoder(points=None, boxes=None, masks=mask_prompts)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return self.sam2_model.sam_mask_encoder(
                image_embeddings=self._low_res_feature(sam_states),
                image_pe=prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
            )

    def decode_masks(self, sam_states: dict, region_embeds: torch.Tensor) -> torch.Tensor:
        """Low-resolution mask logits (N, 256, 256) decoded from region embeddings, one image per region."""
        high_res = [
            x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
            for x, s in zip(sam_states["current_vision_feats"][:-1], sam_states["feat_sizes"][:-1])
        ]
        self._injected_embed[0] = region_embeds.to(next(self.sam2_model.sam_mask_decoder.parameters()).dtype)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            low_res_masks = self.sam2_model._forward_sam_heads(
                backbone_features=self._low_res_feature(sam_states),
                point_inputs=None,
                mask_inputs=None,
                high_res_features=high_res,
                multimask_output=self.sam2_model._use_multimask(is_init_cond_frame=True, point_inputs=None),
            )[3]
        return low_res_masks.squeeze(1)
