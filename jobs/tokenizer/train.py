# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Train the SAMTok-v2 object tokenizer.

    # Single node (8 GPUs, batch_size=16 -> GBS 128; paper GBS 1,024 uses 8 nodes x 8 GPUs = 64 GPUs)
    python -m torch.distributed.run --nnodes=8 --nproc-per-node=8 jobs/tokenizer/train.py \
        --config jobs/tokenizer/t2d2k2048.yaml checkpoint.output_dir=<dir>

Any config value can be overridden with ``key=value`` arguments (dotted keys, list items by index).
Note: this script does not accumulate gradients; GBS = world_size * training.batch_size.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import random
import re
import shutil
import sys
import time

import torch
import torch.distributed as dist
import yaml
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from datalib.dense_label import DenseLabelDataset, collate  # noqa: E402

PROMPTS = ("mask", "box", "point")
logger = logging.getLogger("tokenizer")


def build_model(cfg):
    from safetensors.torch import load_file
    from modeling.tokenizer import RegionTokenizer, RegionTokenizerConfig, SAM2v3Config
    m = cfg.model
    config = RegionTokenizerConfig(
        sam2_config=SAM2v3Config(
            config_file=m.sam2_config_file, ckpt_path=m.sam2_checkpoint, num_region_tokens=m.num_region_tokens
        ),
        codebook_size=m.codebook_size,
        codebook_depth=m.codebook_depth,
        latent_dim=m.latent_dim,
        num_region_tokens=m.num_region_tokens,
        num_points=m.num_points,
        oversample_ratio=m.oversample_ratio,
        importance_sample_ratio=m.importance_sample_ratio,
        vq_loss_weight=m.loss_weights.vq,
        mask_bce_weight=m.loss_weights.mask_bce,
        mask_dice_weight=m.loss_weights.mask_dice,
    )
    model = RegionTokenizer(config)
    if cfg.training.init_from:
        missing, unexpected = model.load_state_dict(load_file(cfg.training.init_from), strict=False)
        logger.info("initialized from %s (missing %d, unexpected %d)", cfg.training.init_from, len(missing), len(unexpected))
    model.apply_default_freeze()
    return model


def build_dataloader(cfg, world_size: int) -> DataLoader:
    datasets = [
        DenseLabelDataset(
            image_tfrecord_glob=d.image_tfrecord_glob,
            object_tfrecord_glob=list(d.object_tfrecord_glob) if OmegaConf.is_list(d.object_tfrecord_glob) else d.object_tfrecord_glob,
            image_size=cfg.data.image_size,
            min_mask_area=d.get("min_mask_area", 100),
            max_objects_per_image=d.get("max_objects_per_image", 8),
        )
        for d in cfg.data.datasets
    ]
    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    sampler = DistributedSampler(dataset, shuffle=True) if world_size > 1 else None
    t = cfg.training
    return DataLoader(
        dataset, batch_size=t.batch_size, sampler=sampler, shuffle=sampler is None, num_workers=t.num_workers,
        collate_fn=collate, pin_memory=True, drop_last=True, persistent_workers=t.num_workers > 0,
    )


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.device = torch.device("cuda")

        model = build_model(cfg).to(self.device)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("parameters: %.1fM trainable / %.1fM", trainable / 1e6, sum(p.numel() for p in model.parameters()) / 1e6)
        self.module = model
        # Prompt dropout leaves some prompt embeddings unused in a step.
        self.model = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True) if self.world_size > 1 else model

        self.dataloader = build_dataloader(cfg, self.world_size)
        t = cfg.training
        self.total_steps = len(self.dataloader) * t.max_epochs
        if t.max_steps > 0:
            self.total_steps = min(self.total_steps, t.max_steps)
        warmup = max(int(self.total_steps * t.warmup_ratio), 1)
        self.optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=t.lr, betas=tuple(t.betas), weight_decay=t.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(self.optimizer, start_factor=1e-5, total_iters=warmup),
                torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=max(self.total_steps - warmup, 1)),
            ],
            milestones=[warmup],
        )
        self.step = 0
        self.epoch = 0
        self._resume()

    def prompts(self) -> dict[str, bool]:
        """Which prompts the encoder sees this step: all of them during the first epochs, then each is
        dropped with probability p, keeping at least one."""
        d = self.cfg.training.prompt_dropout
        if self.epoch < d.enabled_after_epoch:
            return {k: True for k in PROMPTS}
        keep = {k: random.random() >= d.p for k in PROMPTS}
        if not any(keep.values()):
            keep[random.choice(PROMPTS)] = True
        return keep

    def train(self) -> None:
        t, log = self.cfg.training, self.cfg.logging
        logger.info("training %d steps (%d per epoch)", self.total_steps, len(self.dataloader))
        self.model.train()
        tic = time.perf_counter()
        while self.step < self.total_steps:
            if isinstance(self.dataloader.sampler, DistributedSampler):
                self.dataloader.sampler.set_epoch(self.epoch)
            for batch in self.dataloader:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = self.model(
                        pixel_values=batch["pixel_values"].to(self.device),
                        gt_masks=[m.to(self.device) for m in batch["masks"]],
                        gt_boxes=batch["boxes"].to(self.device),
                        points=batch["points"].to(self.device),
                        point_labels=batch["point_labels"].to(self.device),
                        prompts=self.prompts(),
                    )
                out.loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.max_grad_norm)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.step += 1

                if self.step % log.log_interval == 0 and self.rank == 0:
                    used = [(cb.cluster_size_ema >= 1).float().mean().item() for cb in self.module.quantizer.codebooks]
                    elapsed, tic = time.perf_counter() - tic, time.perf_counter()
                    metrics = {
                        "step": self.step, "epoch": self.epoch, "loss": out.loss.item(), "loss_mask": out.loss_mask.item(),
                        "loss_quant": out.loss_quant.item(), "grad_norm": grad_norm.item(), "lr": self.scheduler.get_last_lr()[0],
                        "codebook_use": sum(used) / len(used), "sec_per_step": elapsed / log.log_interval, "time": time.time(),
                    }
                    logger.info(
                        "step %d | loss %.4f | mask %.4f | quant %.4f | grad_norm %.3f | lr %.2e | codebook use %.1f%% | %.2f s/step",
                        self.step, metrics["loss"], metrics["loss_mask"], metrics["loss_quant"], metrics["grad_norm"],
                        metrics["lr"], 100 * metrics["codebook_use"], metrics["sec_per_step"],
                    )
                    with open(os.path.join(self.cfg.checkpoint.output_dir, "metrics.jsonl"), "a") as f:
                        f.write(json.dumps(metrics) + "\n")
                if self.step % self.cfg.checkpoint.save_steps == 0 or self.step == self.total_steps:
                    self.save()
                if self.step >= self.total_steps:
                    break
            self.epoch += 1

    def save(self) -> None:
        if self.rank != 0:
            return
        out = self.cfg.checkpoint.output_dir
        path = os.path.join(out, f"step_{self.step}")
        self.module.save_pretrained(path)
        torch.save(
            {"optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(), "step": self.step, "epoch": self.epoch},
            os.path.join(path, "training_state.pt"),
        )
        logger.info("saved %s", path)
        limit = self.cfg.checkpoint.save_total_limit
        if limit > 0:
            for old in self._checkpoints()[:-limit]:
                shutil.rmtree(old, ignore_errors=True)

    def _checkpoints(self) -> list[str]:
        paths = glob.glob(os.path.join(self.cfg.checkpoint.output_dir, "step_*"))
        return sorted((p for p in paths if os.path.isfile(os.path.join(p, "training_state.pt"))),
                      key=lambda p: int(re.search(r"step_(\d+)$", p).group(1)))

    def _resume(self) -> None:
        if not self.cfg.checkpoint.auto_resume or not (ckpts := self._checkpoints()):
            return
        from safetensors.torch import load_file

        path = ckpts[-1]
        self.module.load_state_dict(load_file(os.path.join(path, "model.safetensors")), strict=False)
        state = torch.load(os.path.join(path, "training_state.pt"), map_location="cpu", weights_only=False)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.step, self.epoch = state["step"], state["epoch"]
        # The interrupted epoch restarts from its first batch.
        logger.info("resumed from %s (step %d, epoch %d)", path, self.step, self.epoch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    args, overrides = parser.parse_known_args()
    cfg = OmegaConf.load(args.config)
    for item in overrides:  # key=value; list items by index, e.g. data.datasets.0.min_mask_area=50
        key, value = item.split("=", 1)
        OmegaConf.update(cfg, key, yaml.safe_load(value), merge=True)

    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    rank = dist.get_rank() if dist.is_initialized() else 0
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"[rank {rank}] %(asctime)s %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
    )
    if rank == 0:
        os.makedirs(cfg.checkpoint.output_dir, exist_ok=True)
        logger.info("config:\n%s", OmegaConf.to_yaml(cfg, resolve=True))
    Trainer(cfg).train()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
