#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# 27B four-teacher MOPD recipe for two 8x80GB nodes (16 GPUs total) via Ray:
#   - Student node: FSDP2 over 8 GPUs, 4 rollout replicas x TP2 (sleep during update)
#   - Teacher node: 4 teachers x 1 TP2 replica each (8 GPUs)
# Start a two-node Ray cluster with the same checkout/venv and export MOPD_RAY_ADDRESS=<head-ip>:6379.
set -euo pipefail
JOB_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

MODE_ARGS=()
DRY_RUN=0
if [[ ${1:-} == train ]]; then
    MODE_ARGS+=(train)
    shift
fi
case "${1:-}" in
    --help)
        echo "Usage: MOPD_RAY_ADDRESS=<head-ip>:6379 $0 [train] [--dry-run|--cfg|--preflight-only] [Hydra overrides]"
        exit 0
        ;;
    --dry-run)
        DRY_RUN=1
        MODE_ARGS+=(--dry-run)
        shift
        ;;
    --cfg|--preflight-only)
        MODE_ARGS+=("$1")
        shift
        ;;
esac
[[ ${SAMTOK_MOPD_DRY_RUN:-0} != 1 ]] || DRY_RUN=1

export MOPD_RECIPE=27b
export PROJECT_NAME=${PROJECT_NAME:-samtokv2_mopd}
export WANDB_MODE=${WANDB_MODE:-offline}
export MOPD_LOGGERS=${MOPD_LOGGERS:-'[console]'}
export SAMTOK_MOPD_DATA_MIX=${SAMTOK_MOPD_DATA_MIX:-original}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-samtokv2_27b_mopd}

# Two-node 16-GPU layout (8 student + 8 teacher GPUs, TP2 across both pools).
export NNODES=${NNODES:-1}
export NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
export GEN_TP=${GEN_TP:-2}
export FSDP_SIZE=${FSDP_SIZE:-8}
export SP_SIZE=${SP_SIZE:-1}
export TEACHER_NNODES=${TEACHER_NNODES:-1}
export TEACHER_POOL_GPUS=${TEACHER_POOL_GPUS:-8}
export TEACHER_TP=${TEACHER_TP:-2}
export TEACHER_GPU_MEM_UTIL=${TEACHER_GPU_MEM_UTIL:-0.75}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.60}

# Paper 27B hyperparameters (batch 64 -> ~1,554 steps on 100K prompts).
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-64}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}
export ACTOR_USE_TORCH_COMPILE=${ACTOR_USE_TORCH_COMPILE:-False}
export ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-True}
export ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-True}
export ACTOR_OFFLOAD_POLICY=${ACTOR_OFFLOAD_POLICY:-False}
export ROLLOUT_ENFORCE_EAGER=${ROLLOUT_ENFORCE_EAGER:-False}
export ROLLOUT_FREE_CACHE_ENGINE=${ROLLOUT_FREE_CACHE_ENGINE:-True}
export TEACHER_ENFORCE_EAGER=${TEACHER_ENFORCE_EAGER:-True}

if (( DRY_RUN )) && [[ -z ${MOPD_RAY_ADDRESS:-} ]]; then
    # Placeholder so --dry-run prints the 16-GPU command without an active cluster.
    export MOPD_RAY_ADDRESS="<head-ip>:6379"
fi

EXTRA_OVERRIDES=(
    ++actor_rollout_ref.rollout.enable_sleep_mode=True
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.rollout.max_num_seqs=32
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.no_enable_prefix_caching=True
)
for slot in seg region_caption vqa dgc; do
    EXTRA_OVERRIDES+=(
        "++distillation.teacher_models.${slot}.inference.enforce_eager=${TEACHER_ENFORCE_EAGER}"
        "++distillation.teacher_models.${slot}.inference.max_num_seqs=32"
        "++distillation.teacher_models.${slot}.inference.max_num_batched_tokens=8192"
        "++distillation.teacher_models.${slot}.inference.engine_kwargs.vllm.no_enable_prefix_caching=True"
    )
done

exec bash "${JOB_ROOT}/train.sh" "${MODE_ARGS[@]}" "${EXTRA_OVERRIDES[@]}" "$@"
