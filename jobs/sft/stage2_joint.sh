#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Stage 2a Joint SFT with ms-swift, from the Stage 1 checkpoint. Expert-SFT (the start of the RES Expert's RL) is
# the same recipe on its own mixture (TRAIN_DATA). Recipe of the released checkpoints (docs/sft.md):
#   LoRA rank 256 / alpha 512 (dropout 0.05) on all linear layers of the language model, plus the 4,098 new
#   vocabulary rows of the input embedding and the output layer (modeling/swift/new_vocab_rows.py); vision encoder,
#   projector and original vocabulary rows frozen. bf16, FlashAttention, samples packed into 8,192-token sequences,
#   global batch 64 packs, AdamW lr 2e-5 (weight decay 0.1, beta2 0.95), cosine schedule with 5% warmup, 1 epoch.
#   27B: DeepSpeed ZeRO-3 and non-reentrant gradient checkpointing. Node 0 then merges the LoRA and the new rows
#   into $OUT/merged (jobs/sft/merge_lora.py).
#
# Required: STAGE1_MODEL (Hugging Face checkpoint), TRAIN_DATA (space-separated ms-swift datasets: JSONL files, each
# optionally `<file>#<rows>` to subsample or repeat it), IMAGE_GLOBS (space-separated `<glob>` or `<glob>::<index>`
# of keyed image TFRecords; or SAMTOK_IMAGE_GLOBS, comma-separated), OUT.
# Optional: SIZE (0.8b, 2b, 4b, 9b, 27b; default 4b), CACHED_DATA (space-separated `<dir>/train[#rows]` written by
# jobs/sft/stage2_cache.sh; used with or instead of TRAIN_DATA), NPROC (GPUs per node, 8), NNODES, NODE_RANK,
# MASTER_ADDR, MASTER_PORT (or DIST_ARGS: torch.distributed.run arguments), GBS (64), MBS (1), DEEPSPEED, MAX_STEPS,
# RESUME (checkpoint directory), SAVE_STEPS (1000), REPORT_TO (tensorboard), MERGE_DEVICE (cpu), PY (Python of
# envs/swift). Extra arguments go to `swift sft`.
#   --dry-run prints the commands; --merge-only merges the last checkpoint of $OUT/train.
#
#   STAGE1_MODEL=runs/stage1_4b/hf_export/iter_0022870 TRAIN_DATA="data/res.jsonl#534576 data/gres.jsonl#837376 ..." \
#   IMAGE_GLOBS='data/images/coco/*.tfrecord data/images/sa1b/*.tfrecord' OUT=runs/joint_4b SIZE=4b \
#     bash jobs/sft/stage2_joint.sh
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
SIZE=${SIZE:-4b}
: "${STAGE1_MODEL:?set STAGE1_MODEL}" "${OUT:?set OUT}"
START_MODEL=$STAGE1_MODEL
MBS=${MBS:-1}
SEQ=${SEQ:-8192}
case $SIZE in
    0.8b|2b|4b|9b) DEEPSPEED=${DEEPSPEED:-} ;;
    27b)
        DEEPSPEED=${DEEPSPEED:-zero3}
        GC_KWARGS=${GC_KWARGS:-'{"use_reentrant": false}'}
        ;;
    *) echo "unknown SIZE=$SIZE (0.8b, 2b, 4b, 9b, 27b)" >&2; exit 2 ;;
esac
source "$REPO/jobs/sft/swift_common.sh"

DATA_ARGS=()
[[ -n ${TRAIN_DATA:-} ]] && { read -r -a _data <<<"$TRAIN_DATA"; DATA_ARGS+=(--dataset "${_data[@]}"); }
[[ -n ${CACHED_DATA:-} ]] && { read -r -a _cached <<<"$CACHED_DATA"; DATA_ARGS+=(--cached_dataset "${_cached[@]}"); }
if (( ${#DATA_ARGS[@]} == 0 && ! MERGE_ONLY )); then
    echo "set TRAIN_DATA and/or CACHED_DATA" >&2
    exit 2
fi

echo "stage-2a joint SFT ($SIZE): $WORLD GPUs x $MBS pack x $GRAD_ACCUM accumulation = $GBS packs of <= $SEQ tokens"
train_and_merge \
    --model "$STAGE1_MODEL" --model_type qwen3_5 --template qwen3_5 \
    "${DATA_ARGS[@]}" \
    --custom_register_path "$REPO/modeling/swift/keyed_images.py" "$REPO/modeling/swift/new_vocab_rows.py" \
    --tuner_type lora --lora_rank 256 --lora_alpha 512 --lora_dropout 0.05 --target_modules all-linear \
    --freeze_vit true --freeze_aligner true --torch_dtype bfloat16 --attn_impl flash_attn \
    --packing true --padding_free true --lazy_tokenize false --streaming false \
    --max_length "$SEQ" --truncation_strategy delete --loss_scale default \
    --learning_rate 2e-5 --lr_scheduler_type cosine --warmup_ratio 0.05 --weight_decay 0.1 --adam_beta2 0.95 \
    --num_train_epochs 1 --per_device_train_batch_size "$MBS" --gradient_accumulation_steps "$GRAD_ACCUM" \
    --gradient_checkpointing true --vit_gradient_checkpointing false "${OPTIONAL_ARGS[@]}" \
    --split_dataset_ratio 0 --dataset_num_proc "${DATASET_NUM_PROC:-64}" --packing_num_proc "${PACKING_NUM_PROC:-32}" \
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS:-8}" \
    --save_steps "${SAVE_STEPS:-1000}" --save_total_limit "${SAVE_TOTAL_LIMIT:-8}" --logging_steps "${LOGGING_STEPS:-10}" \
    --report_to "${REPORT_TO:-tensorboard}" --add_version false --output_dir "$OUT/train" \
    "${EXTRA_ARGS[@]}"
