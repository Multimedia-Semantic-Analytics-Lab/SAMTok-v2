#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Stage 2b Cold-start SFT with ms-swift, from the merged Joint SFT checkpoint, on ~80K expert responses (the start of
# MOPD). Recipe of the released checkpoints (docs/sft.md):
#   LoRA rank 128 / alpha 256 (dropout 0.05) on all linear layers of the language model; vision encoder, projector
#   and vocabulary frozen. bf16, FlashAttention, no packing (padding-free batches), at most 12,288 tokens (longer
#   rows are dropped), template samtok_coldstart (modeling/swift/coldstart_template.py) with the loss on the final
#   answer and its <|im_end|> only, global batch 64, AdamW lr 1e-5 (weight decay 0.1, beta2 0.95), cosine schedule
#   with 5% warmup, 1 epoch. Per-size GPUs x batch x accumulation and DeepSpeed as in the released runs:
#     0.8b 8 x 8 x 1 ZeRO-2 | 2b 8 x 4 x 2 ZeRO-2 | 4b 8 x 1 x 8 DDP | 9b 8 x 2 x 4 ZeRO-2 | 27b 16 x 1 x 4 ZeRO-3
#   Node 0 then merges the LoRA into $OUT/merged (jobs/sft/merge_lora.py), keeping the Joint SFT chat template.
#
# Required: JOINT_MODEL (merged Joint SFT checkpoint), TRAIN_DATA (JSONL whose final assistant turns start with
# "<think>" for RES/GRES/MRRS and "<think>\n\n</think>\n\n" otherwise), IMAGE_GLOBS (space-separated) or
# SAMTOK_IMAGE_GLOBS (comma-separated), OUT.
# Optional: SIZE (0.8b, 2b, 4b, 9b, 27b; default 4b), NPROC (GPUs per node, 8), NNODES, NODE_RANK, MASTER_ADDR,
# MASTER_PORT (or DIST_ARGS), GBS (64), MBS / DEEPSPEED (size preset), MAX_STEPS, RESUME, SAVE_STEPS (250),
# REPORT_TO (tensorboard), MERGE_DEVICE (cpu), PY. Extra arguments go to `swift sft`.
#   --dry-run prints the commands; --merge-only merges the last checkpoint of $OUT/train.
#
#   JOINT_MODEL=runs/joint_4b/merged TRAIN_DATA=data/coldstart_80k.jsonl IMAGE_GLOBS='data/images/*/*.tfrecord' \
#   OUT=runs/coldstart_4b SIZE=4b bash jobs/sft/stage2_coldstart.sh
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
SIZE=${SIZE:-4b}
: "${JOINT_MODEL:?set JOINT_MODEL}" "${OUT:?set OUT}"
START_MODEL=$JOINT_MODEL
SEQ=${SEQ:-12288}
case $SIZE in
    0.8b) MBS=${MBS:-8}; DEEPSPEED=${DEEPSPEED-zero2}; WORKERS=4 ;;
    2b) MBS=${MBS:-4}; DEEPSPEED=${DEEPSPEED-zero2}; WORKERS=4 ;;
    4b) MBS=${MBS:-1}; DEEPSPEED=${DEEPSPEED-}; WORKERS=2 ;;
    9b) MBS=${MBS:-2}; DEEPSPEED=${DEEPSPEED-zero2}; WORKERS=8 ;;
    27b) MBS=${MBS:-1}; DEEPSPEED=${DEEPSPEED-zero3}; WORKERS=2 ;;
    *) echo "unknown SIZE=$SIZE (0.8b, 2b, 4b, 9b, 27b)" >&2; exit 2 ;;
esac
source "$REPO/jobs/sft/swift_common.sh"
if [[ -z ${TRAIN_DATA:-} ]] && (( ! MERGE_ONLY )); then
    echo "set TRAIN_DATA" >&2
    exit 2
fi

echo "stage-2b cold-start SFT ($SIZE): $WORLD GPUs x $MBS x $GRAD_ACCUM accumulation = global batch $GBS"
train_and_merge \
    --model "$JOINT_MODEL" --model_type qwen3_5 --template samtok_coldstart \
    --dataset "${TRAIN_DATA:-}" \
    --custom_register_path "$REPO/modeling/swift/keyed_images.py" "$REPO/modeling/swift/coldstart_template.py" \
    --tuner_type lora --lora_rank 128 --lora_alpha 256 --lora_dropout 0.05 --target_modules all-linear \
    --freeze_vit true --freeze_aligner true --torch_dtype bfloat16 --attn_impl flash_attn \
    --packing false --padding_free true --lazy_tokenize true \
    --max_length "$SEQ" --truncation_strategy delete --strict true --loss_scale last_round \
    --learning_rate 1e-5 --lr_scheduler_type cosine --warmup_ratio 0.05 --weight_decay 0.1 --adam_beta2 0.95 \
    --num_train_epochs 1 --per_device_train_batch_size "$MBS" --gradient_accumulation_steps "$GRAD_ACCUM" \
    --gradient_checkpointing true "${OPTIONAL_ARGS[@]}" \
    --split_dataset_ratio 0 --dataset_num_proc 1 --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-$WORKERS}" \
    --save_steps "${SAVE_STEPS:-250}" --save_total_limit "${SAVE_TOTAL_LIMIT:-2}" --logging_steps "${LOGGING_STEPS:-5}" \
    --report_to "${REPORT_TO:-tensorboard}" --add_version false --output_dir "$OUT/train" \
    "${EXTRA_ARGS[@]}"
