# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Mask reconstruction losses on importance-sampled points (Mask2Former / PointRend style)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = torch.finfo(torch.float32).eps


def point_sample(inputs: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample ``inputs`` (N, C, H, W) at ``points`` (N, P, 2) in [0, 1]^2 -> (N, C, P)."""
    return F.grid_sample(inputs, points.unsqueeze(2) * 2.0 - 1.0, align_corners=False).squeeze(3)


@torch.no_grad()
def uncertain_point_coords(
    logits: torch.Tensor, num_points: int, oversample_ratio: float, importance_sample_ratio: float
) -> torch.Tensor:
    """Sample ``num_points`` coordinates per mask, mostly where the logits are closest to 0.

    ``logits`` is (N, 1, H, W); returns (N, num_points, 2) in [0, 1]^2.
    """
    n = logits.shape[0]
    num_sampled = int(num_points * oversample_ratio)
    coords = torch.rand(n, num_sampled, 2, device=logits.device)
    uncertainty = -point_sample(logits, coords).abs()[:, 0]
    num_uncertain = int(importance_sample_ratio * num_points)
    idx = uncertainty.topk(num_uncertain, dim=1).indices
    coords = torch.gather(coords, 1, idx.unsqueeze(-1).expand(-1, -1, 2))
    if num_points > num_uncertain:
        coords = torch.cat([coords, torch.rand(n, num_points - num_uncertain, 2, device=logits.device)], dim=1)
    return coords


def sampled_mask_losses(
    logits: torch.Tensor,
    gt_masks: torch.Tensor,
    num_points: int,
    oversample_ratio: float,
    importance_sample_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean BCE (over all sampled points) and naive Dice (over masks) of (N, H, W) logits vs. GT masks."""
    logits = logits.unsqueeze(1).float()
    coords = uncertain_point_coords(logits, num_points, oversample_ratio, importance_sample_ratio)
    with torch.no_grad():
        target = point_sample(gt_masks.unsqueeze(1).float(), coords).squeeze(1)
    pred = point_sample(logits, coords).squeeze(1)

    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    bce = bce.sum() / (pred.numel() + 1e-4 + EPS)

    prob = pred.sigmoid()
    dice = 1 - (2 * (prob * target).sum(1) + 1.0) / (prob.sum(1) + target.sum(1) + 1.0)
    dice = dice.sum() / (pred.shape[0] + 1e-4 + EPS)
    return bce, dice
