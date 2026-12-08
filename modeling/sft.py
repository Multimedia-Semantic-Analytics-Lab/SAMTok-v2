# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Supervised fine-tuning of a SAMTok-v2 (Qwen3.5-VL) checkpoint with Megatron-Bridge.

Starts from a Hugging Face checkpoint, trains with Megatron-Core on packs of conversations (at most
``--seq-length`` tokens each, without cross-conversation attention or linear-attention state), and writes
Megatron checkpoints plus a Hugging Face export of each saved iteration (``<out>/checkpoints/iter_*/hf``).
Batch sizes count packs; the loss is averaged over all trained tokens of the global batch.

    python -m torch.distributed.run --standalone --nproc-per-node=8 -m modeling.sft \
        --hf-path <ckpt> --train-data <train.jsonl> --image-tfrecord-glob '<images>/*.tfrecord' \
        --out <dir> --size 4b --train-iters 1000
"""

from __future__ import annotations

import argparse
import os
import sys

from megatron.bridge.recipes.qwen_vl import qwen35_vl
from megatron.bridge.training.finetune import finetune

from modeling.data import PackedSFTProvider
from modeling.packing import forward_step

RECIPES = {
    "0.8b": qwen35_vl.qwen35_vl_800m_sft_config,
    "2b": qwen35_vl.qwen35_vl_2b_sft_config,
    "4b": qwen35_vl.qwen35_vl_4b_sft_config,
    "9b": qwen35_vl.qwen35_vl_9b_sft_config,
    "27b": qwen35_vl.qwen35_vl_27b_sft_config,
    "35b-a3b": qwen35_vl.qwen35_vl_35b_a3b_sft_config,
}


def build_config(args: argparse.Namespace):
    cfg = RECIPES[args.size](hf_path=args.hf_path)

    cfg.model.seq_length = args.seq_length
    # Average the loss over all trained tokens of the global batch, as packs hold different token counts.
    cfg.model.calculate_per_token_loss = True
    cfg.ddp.average_in_collective = False
    cfg.model.tensor_model_parallel_size = args.tp
    if args.ep is not None:
        cfg.model.expert_model_parallel_size = args.ep
    cfg.model.freeze_vision_model = args.freeze_vision
    cfg.model.freeze_vision_projection = args.freeze_vision
    # The fused wgrad accumulation of non-TE linears needs APEX's CUDA extension, which the image lacks.
    cfg.model.gradient_accumulation_fusion = False
    if not args.mtp:
        cfg.model.mtp_num_layers = None
    cfg.model.cross_entropy_fusion_impl = args.cross_entropy_impl
    if args.attention_backend:
        from megatron.core.transformer.enums import AttnBackend

        cfg.model.attention_backend = AttnBackend[args.attention_backend]
    cfg.logger.timing_log_level = args.timing_log_level
    if args.recompute:
        cfg.model.recompute_granularity = "full"
        cfg.model.recompute_method = "uniform"
        cfg.model.recompute_num_layers = 1
        cfg.model.recompute_modules = None

    cfg.dataset = PackedSFTProvider(
        seq_length=args.seq_length,
        hf_processor_path=args.hf_path,
        train_data_path=args.train_data,
        image_tfrecord_globs=args.image_tfrecord_glob,
        image_folder=args.image_folder,
        max_image_tokens=args.max_image_tokens,
        seed=args.seed,
        num_workers=args.num_workers,
        data_sharding=True,
        pin_memory=True,
        persistent_workers=False,
    )

    cfg.train.train_iters = args.train_iters
    cfg.train.global_batch_size = args.global_batch_size
    cfg.train.micro_batch_size = args.micro_batch_size
    cfg.optimizer.lr = args.lr
    cfg.optimizer.min_lr = args.lr * 0.1
    if args.optimizer_cpu_offload:
        # Keep the Adam states and update on the host, e.g. to fit 35B-A3B full SFT on one 8-GPU node.
        cfg.optimizer.optimizer_cpu_offload = True
        cfg.optimizer.optimizer_offload_fraction = 1.0
        cfg.optimizer.overlap_cpu_optimizer_d2h_h2d = True
        cfg.optimizer.use_precision_aware_optimizer = True
    cfg.scheduler.lr_warmup_iters = min(args.warmup_iters, args.train_iters)
    cfg.scheduler.lr_decay_iters = args.train_iters
    cfg.validation.eval_iters = 0

    cfg.checkpoint.pretrained_checkpoint = args.hf_path
    cfg.checkpoint.save = f"{args.out}/checkpoints"
    cfg.checkpoint.load = f"{args.out}/checkpoints"
    cfg.checkpoint.save_interval = args.save_interval
    cfg.checkpoint.save_optim = not args.no_save_optim
    cfg.checkpoint.most_recent_k = args.keep_last
    cfg.checkpoint.also_save_hf_checkpoint = True
    cfg.checkpoint.hf_source_path = args.hf_path
    cfg.logger.tensorboard_dir = f"{args.out}/tensorboard"
    cfg.logger.log_interval = 1
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf-path", required=True, help="Hugging Face checkpoint to start from")
    parser.add_argument("--train-data", required=True, help="JSONL of {messages, images} with <jsonl>.index.npz")
    parser.add_argument("--image-tfrecord-glob", action="append", default=[], help="keyed image TFRecords (repeatable)")
    parser.add_argument("--image-folder", default=None, help="root for image refs that are relative file paths")
    parser.add_argument("--max-image-tokens", type=int, default=2048, help="visual tokens per image at most")
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", choices=sorted(RECIPES), default="0.8b")
    parser.add_argument("--seq-length", type=int, default=5120, help="pack capacity in tokens")
    parser.add_argument("--train-iters", type=int, default=1000)
    parser.add_argument("--global-batch-size", type=int, default=256, help="packs per optimizer step")
    parser.add_argument("--micro-batch-size", type=int, default=1, help="packs per forward pass")
    parser.add_argument("--seed", type=int, default=1234, help="packing and pack-order seed")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup-iters", type=int, default=50)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--no-save-optim", action="store_true", help="save weights only (no resume of the optimizer)")
    parser.add_argument("--keep-last", type=int, default=-1, help="keep only the K latest checkpoints (-1: all)")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--ep", type=int, default=None, help="expert parallel size (MoE); default: the recipe's")
    parser.add_argument("--optimizer-cpu-offload", action="store_true")
    parser.add_argument("--recompute", action="store_true", help="full activation recompute of every layer")
    parser.add_argument("--cross-entropy-impl", choices=["native", "te"], default="native", help="fused cross-entropy kernel")
    parser.add_argument("--attention-backend", choices=["flash", "fused", "unfused", "local", "auto"], default=None)
    parser.add_argument("--timing-log-level", type=int, default=0, help="Megatron timers: 0 off, 1 or 2 per-phase times")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--freeze-vision", action="store_true", help="freeze the vision encoder and its merger")
    parser.add_argument("--mtp", action="store_true", help="keep the multi-token-prediction head and loss")
    args = parser.parse_args()
    # Megatron runs `make` on its dataset helpers at startup; with this environment's bin/ first on
    # PATH it resolves python3-config and finds the image's prebuilt extension instead of rebuilding.
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
    finetune(build_config(args), forward_step)


if __name__ == "__main__":
    main()
