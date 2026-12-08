# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Residual vector quantizer with EMA codebooks and restart of unused codes."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn as nn


class VQEmbedding(nn.Embedding):
    """One codebook. The last row is a padding entry; codes index rows [0, codebook_size)."""

    def __init__(self, codebook_size: int, embedding_dim: int, decay: float = 0.99, eps: float = 1e-5):
        super().__init__(codebook_size + 1, embedding_dim, padding_idx=codebook_size)
        self.decay = decay
        self.eps = eps
        self.codebook_size = codebook_size
        self.weight.requires_grad_(False)
        self.register_buffer("cluster_size_ema", torch.zeros(codebook_size))
        self.register_buffer("embed_ema", self.weight[:-1].detach().clone())

    @torch.no_grad()
    def find_nearest(self, inputs: torch.Tensor) -> torch.Tensor:
        codebook = self.weight[:-1]
        flat = inputs.reshape(-1, codebook.shape[1])
        distances = torch.addmm(
            flat.pow(2).sum(1, keepdim=True) + codebook.pow(2).sum(1)[None], flat, codebook.t(), alpha=-2.0
        )
        return distances.argmin(-1).reshape(inputs.shape[:-1])

    @torch.no_grad()
    def _update(self, vectors: torch.Tensor, codes: torch.Tensor) -> None:
        dim = self.weight.shape[1]
        vectors = vectors.reshape(-1, dim)
        codes = codes.reshape(-1)
        one_hot = vectors.new_zeros(self.codebook_size, vectors.shape[0])
        one_hot.scatter_(0, codes[None], 1.0)
        cluster_size = one_hot.sum(1)
        cluster_sum = one_hot @ vectors
        if dist.is_initialized():
            dist.all_reduce(cluster_sum)
            dist.all_reduce(cluster_size)
        self.cluster_size_ema.mul_(self.decay).add_(cluster_size, alpha=1 - self.decay)
        self.embed_ema.mul_(self.decay).add_(cluster_sum, alpha=1 - self.decay)

        # Restart codes whose usage fell below one assignment with random (noisy) inputs.
        if vectors.shape[0] < self.codebook_size:
            repeats = math.ceil(self.codebook_size / vectors.shape[0])
            vectors = vectors.repeat(repeats, 1)
            vectors = vectors + torch.rand_like(vectors) * (0.01 / math.sqrt(dim))
        candidates = vectors[torch.randperm(vectors.shape[0], device=vectors.device)][: self.codebook_size]
        if dist.is_initialized():
            dist.broadcast(candidates, 0)
        used = (self.cluster_size_ema >= 1).float()
        self.embed_ema.mul_(used[:, None]).add_(candidates * (1 - used[:, None]))
        self.cluster_size_ema.mul_(used).add_(1 - used)

        n = self.cluster_size_ema.sum()
        normalized = n * (self.cluster_size_ema + self.eps) / (n + self.codebook_size * self.eps)
        self.weight[:-1] = self.embed_ema / normalized[:, None]

    def forward(self, inputs: torch.Tensor, freeze_codebook: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        codes = self.find_nearest(inputs)
        # Look the codes up before the EMA update, so this step uses the current codebook.
        quant = super().forward(codes)
        if self.training and not freeze_codebook:
            self._update(inputs, codes)
        return quant, codes


class ResidualQuantizer(nn.Module):
    """``codebook_depth`` codebooks, each quantizing the residual left by the previous ones."""

    def __init__(self, codebook_size: int, latent_dim: int, codebook_depth: int, decay: float = 0.99):
        super().__init__()
        self.codebook_depth = codebook_depth
        self.codebooks = nn.ModuleList(
            VQEmbedding(codebook_size, latent_dim, decay=decay) for _ in range(codebook_depth)
        )

    def forward(self, x: torch.Tensor, freeze_codebook: bool = False):
        """Returns (straight-through quantized x, commitment loss, codes of shape (*x.shape[:-1], depth))."""
        residual = x.detach().clone()
        total = torch.zeros_like(x)
        partial_sums, codes = [], []
        for codebook in self.codebooks:
            quant, code = codebook(residual, freeze_codebook)
            residual.sub_(quant)
            total.add_(quant)
            partial_sums.append(total.clone())
            codes.append(code)
        commitment = torch.stack([(x - q.detach()).pow(2).mean() for q in partial_sums]).mean()
        return x + (partial_sums[-1] - x).detach(), commitment, torch.stack(codes, dim=-1)

    @torch.no_grad()
    def embed_code(self, codes: torch.Tensor) -> torch.Tensor:
        """Sum of the codebook rows for (N, depth) codes -> (N, latent_dim)."""
        return sum(self.codebooks[d].weight[codes[:, d]] for d in range(self.codebook_depth))
