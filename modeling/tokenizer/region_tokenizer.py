# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""SAMTok-v2 object tokenizer: any region prompt -> ``codebook_depth`` discrete codes -> mask.

    image, prompts --SAM2 + region encoder--> (T, 256) region embeddings
                   --concate MLP--> 256-d latent --residual VQ--> codes (depth D, codebook size K)
                   --deconcate MLP--> (T, 256) --SAM2 mask decoder--> mask

The released codec uses T = 2, D = 2, K = 2048: every mask becomes two codes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import PretrainedConfig, PreTrainedModel
from transformers.utils import ModelOutput

from modeling.tokenizer.losses import sampled_mask_losses
from modeling.tokenizer.quantizer import ResidualQuantizer
from modeling.tokenizer.region_encoder import SAM2v3Config, SAM2v3Wrapper

PROMPTS = ("mask", "box", "point")


class RegionTokenizerConfig(PretrainedConfig):
    model_type = "region_tokenizer"
    sub_configs = {"sam2_config": SAM2v3Config}

    def __init__(
        self,
        sam2_config: dict | SAM2v3Config | None = None,
        codebook_size: int = 2048,
        codebook_depth: int = 2,
        latent_dim: int = 256,
        num_region_tokens: int = 2,
        num_points: int = 12544,
        oversample_ratio: float = 3.0,
        importance_sample_ratio: float = 0.75,
        vq_loss_weight: float = 0.25,
        mask_bce_weight: float = 2.0,
        mask_dice_weight: float = 0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if sam2_config is None:
            sam2_config = SAM2v3Config(num_region_tokens=num_region_tokens)
        elif isinstance(sam2_config, dict):
            sam2_config = SAM2v3Config(**sam2_config)
        self.sam2_config = sam2_config
        self.codebook_size = codebook_size
        self.codebook_depth = codebook_depth
        self.latent_dim = latent_dim
        self.num_region_tokens = num_region_tokens
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.vq_loss_weight = vq_loss_weight
        self.mask_bce_weight = mask_bce_weight
        self.mask_dice_weight = mask_dice_weight


@dataclass
class RegionTokenizerOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    loss_quant: Optional[torch.FloatTensor] = None
    loss_mask: Optional[torch.FloatTensor] = None
    pred_masks: Optional[torch.FloatTensor] = None
    quant_codes: Optional[torch.LongTensor] = None


class RegionTokenizer(PreTrainedModel):
    config_class = RegionTokenizerConfig
    base_model_prefix = ""

    def __init__(self, config: RegionTokenizerConfig):
        super().__init__(config)
        self.model = SAM2v3Wrapper(config.sam2_config)
        width = self.model.hidden_dim * config.num_region_tokens
        self.concate = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, config.latent_dim), nn.GELU(),
            nn.Linear(config.latent_dim, config.latent_dim),
        )
        self.deconcate = nn.Sequential(
            nn.LayerNorm(config.latent_dim), nn.Linear(config.latent_dim, width), nn.GELU(), nn.Linear(width, width),
        )
        self.quantizer = ResidualQuantizer(config.codebook_size, config.latent_dim, config.codebook_depth)

    @classmethod
    def load(cls, path: str, sam2_checkpoint: Optional[str] = None) -> "RegionTokenizer":
        """Load a saved tokenizer (``config.json`` + ``model.safetensors``) from a local directory or a
        Hugging Face Hub repository id. SAM2 is first built from ``sam2_checkpoint`` when given; every
        tokenizer weight is then overwritten by the saved ``model.safetensors``."""
        config = RegionTokenizerConfig.from_pretrained(path)
        config.sam2_config.ckpt_path = sam2_checkpoint
        model = cls(config)
        if os.path.isdir(path):
            weights_path = os.path.join(path, "model.safetensors")
        else:
            from huggingface_hub import hf_hub_download

            weights_path = hf_hub_download(repo_id=path, filename="model.safetensors")
        missing, unexpected = model.load_state_dict(load_file(weights_path), strict=False)
        unexpected = [k for k in unexpected if not k.startswith(("model.text_encoder.", "model.text_proj."))]
        if missing or unexpected:
            raise ValueError(f"{path}: missing {missing[:5]}..., unexpected {unexpected[:5]}...")
        return model

    def apply_default_freeze(self) -> None:
        """Freeze SAM2 except its mask decoder (without the IoU / object-score heads); train the region
        encoder, prompt tokens, projections and codebook."""
        sam2 = self.model.sam2_model
        sam2.requires_grad_(False)
        sam2.sam_mask_decoder.requires_grad_(True)
        for name in ("pred_obj_score_head", "iou_prediction_head"):
            head = getattr(sam2.sam_mask_decoder, name, None)
            if head is not None:
                head.requires_grad_(False)
        sam2.sam_mask_encoder.requires_grad_(True)
        self.model.modality_embed.requires_grad_(True)
        for token in (self.model.absent_box_token, self.model.absent_point_token, self.model.absent_text_token):
            token.requires_grad_(True)

    def _image_states(self, pixel_values: torch.Tensor, num_regions: list[int]) -> dict:
        """SAM2 features of each image, repeated once per region of that image."""
        images = torch.stack([self.model.preprocess_image(pv) for pv in pixel_values])
        states = self.model.get_sam2_embeddings(images)
        for key in ("current_vision_feats", "current_vision_pos_embeds"):
            states[key] = [torch.repeat_interleave(f, torch.tensor(num_regions, device=f.device), dim=1) for f in states[key]]
        return states

    def _quantize(self, region_embeds: torch.Tensor, freeze_codebook: bool = False):
        n, t, c = region_embeds.shape
        latent = self.concate(region_embeds.reshape(n, 1, t * c).to(self.concate[0].weight.dtype))
        quant, vq_loss, codes = self.quantizer(latent, freeze_codebook)
        return self._dequantize(quant), vq_loss, codes.squeeze(1)

    def _dequantize(self, latent: torch.Tensor) -> torch.Tensor:
        embeds = self.deconcate(latent.to(self.deconcate[0].weight.dtype))
        return embeds.reshape(embeds.shape[0], self.config.num_region_tokens, -1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        gt_masks: list[torch.Tensor],
        gt_boxes: torch.Tensor,
        boxes_valid: Optional[torch.Tensor] = None,
        points: Optional[torch.Tensor] = None,
        point_labels: Optional[torch.Tensor] = None,
        prompts: Optional[dict[str, bool]] = None,
        freeze_codebook: bool = False,
    ) -> RegionTokenizerOutput:
        """Training forward.

        pixel_values: (B, 3, H, W) uint8; gt_masks: per image (N_i, H, W) bool; gt_boxes: (N, 4) normalized
        xyxy for all N = sum(N_i) regions; points / point_labels: (N, P, 2) / (N, P); prompts: which of
        mask / box / point the encoder sees (default: all).
        """
        cfg = self.config
        keep = {k: True for k in PROMPTS} | (prompts or {})
        n = gt_boxes.shape[0]
        states = self._image_states(pixel_values, [m.shape[0] for m in gt_masks])
        if boxes_valid is None:
            boxes_valid = torch.ones(n, dtype=torch.bool, device=gt_boxes.device)
        if not keep["box"]:
            gt_boxes, boxes_valid = torch.zeros_like(gt_boxes), torch.zeros_like(boxes_valid)

        region_embeds = self.model.encode_region_inputs(
            states,
            mask_prompts=self.model.mask_prompts(gt_masks) if keep["mask"] else None,
            boxes=gt_boxes,
            boxes_valid=boxes_valid,
            points=points if keep["point"] else None,
            point_labels=point_labels if keep["point"] else None,
        )
        quant_embeds, vq_loss, codes = self._quantize(region_embeds, freeze_codebook)
        pred = self.model.decode_masks(states, quant_embeds).float()

        gt = torch.cat([F.interpolate(m.unsqueeze(1).float(), size=pred.shape[-2:], mode="nearest") for m in gt_masks]).squeeze(1)
        bce, dice = sampled_mask_losses(pred, gt, cfg.num_points, cfg.oversample_ratio, cfg.importance_sample_ratio)
        loss_quant = vq_loss.float() * cfg.vq_loss_weight
        loss_mask = cfg.mask_bce_weight * bce + cfg.mask_dice_weight * dice
        return RegionTokenizerOutput(
            loss=loss_quant + loss_mask,
            loss_quant=loss_quant.detach(),
            loss_mask=loss_mask.detach(),
            pred_masks=pred,
            quant_codes=codes,
        )

    @torch.no_grad()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def encode(self, pixel_values: torch.Tensor, masks: list[torch.Tensor]) -> torch.Tensor:
        """Codes (N, codebook_depth) of the masks of each image, from the mask prompt alone."""
        states = self._image_states(pixel_values, [m.shape[0] for m in masks])
        n = sum(m.shape[0] for m in masks)
        device = pixel_values.device
        region_embeds = self.model.encode_region_inputs(
            states, mask_prompts=self.model.mask_prompts(masks), boxes=torch.zeros(n, 4, device=device),
            boxes_valid=torch.zeros(n, dtype=torch.bool, device=device),
        )
        return self._quantize(region_embeds, freeze_codebook=True)[2]

    @torch.no_grad()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def encode_prompts(
        self,
        pixel_values: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
        boxes: Optional[torch.Tensor] = None,
        points: Optional[torch.Tensor] = None,
        point_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Codes (N, codebook_depth) of N regions of one image, each given by any combination of prompts.

        pixel_values: (1, 3, H, W) uint8; masks: (N, H', W') bool at any resolution; boxes: (N, 4) normalized
        xyxy; points: (N, P, 2) normalized xy with point_labels (N, P), 1 = foreground point, -1 = padding
        (default: all 1). A prompt type left as None is replaced by its learned absent token.
        """
        given = [p for p in (masks, boxes, points) if p is not None]
        if not given:
            raise ValueError("encode_prompts needs at least one of masks, boxes or points")
        n = given[0].shape[0]
        device = pixel_values.device
        states = self._image_states(pixel_values, [n])
        if boxes is None:
            boxes, boxes_valid = torch.zeros(n, 4, device=device), torch.zeros(n, dtype=torch.bool, device=device)
        else:
            boxes, boxes_valid = boxes.float(), torch.ones(n, dtype=torch.bool, device=device)
        if points is not None:
            points = points.float()
            if point_labels is None:
                point_labels = torch.ones(points.shape[:2], dtype=torch.long, device=device)
        region_embeds = self.model.encode_region_inputs(
            states,
            mask_prompts=self.model.mask_prompts([masks]) if masks is not None else None,
            boxes=boxes,
            boxes_valid=boxes_valid,
            points=points,
            point_labels=point_labels,
        )
        return self._quantize(region_embeds, freeze_codebook=True)[2]

    @torch.no_grad()
    def decode(
        self,
        pixel_values: torch.Tensor,
        codes: list[torch.Tensor],
        output_size: Optional[tuple[int, int]] = None,
        chunk_size: int = 16,
    ) -> list[torch.Tensor]:
        """Mask logits per image from per-image codes (N_i, codebook_depth), bilinearly resized from the decoder's
        256 x 256 output to ``output_size`` (H, W), by default the input resolution.

        Only SAM2 runs in bfloat16; the code embedding and its projection stay in float32. Regions are decoded in
        chunks of ``chunk_size``, the most the SAM2 attention kernels accept in one batch."""
        images = torch.stack([self.model.preprocess_image(pv) for pv in pixel_values])
        image_states = self.model.get_sam2_embeddings(images)
        size = output_size or pixel_values.shape[-2:]
        results = []
        for i, image_codes in enumerate(codes):
            chunks = [torch.empty(0, *size, device=pixel_values.device)]
            for start in range(0, image_codes.shape[0], chunk_size):
                chunk = image_codes[start : start + chunk_size]
                states = {"feat_sizes": image_states["feat_sizes"]}
                for key in ("current_vision_feats", "current_vision_pos_embeds"):
                    states[key] = [f[:, i : i + 1].repeat(1, chunk.shape[0], 1) for f in image_states[key]]
                logits = self.model.decode_masks(states, self._dequantize(self.quantizer.embed_code(chunk)))
                chunks.append(F.interpolate(logits.unsqueeze(1).float(), size=size, mode="bilinear", align_corners=False).squeeze(1))
            results.append(torch.cat(chunks))
        return results
