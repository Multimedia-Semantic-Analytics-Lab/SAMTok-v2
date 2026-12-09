#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Backend for train.sh; shared argument assembly also serves --dry-run.
set -euo pipefail
JOB_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${JOB_ROOT}/env.sh"
REPO_ROOT=${MOPD_REPO_ROOT}
PYTHON_BIN=${MOPD_PYTHON}
REWARD_FN_PATH=${REPO_ROOT}/modeling/mopd/reward.py
########################### user-adjustable ###########################
DEVICE=gpu
INFER_BACKEND=${INFER_BACKEND:-vllm}

PROJECT_NAME=${PROJECT_NAME:-samtokv2_mopd}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-samtokv2_mopd}
NNODES=${NNODES:-1}

# Student pool. Default uses 4 cards for rollout DP + FSDP training.
NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}
GEN_TP=${GEN_TP:-1}
FSDP_SIZE=${FSDP_SIZE:-${NGPUS_PER_NODE}}
SP_SIZE=${SP_SIZE:-1}

SEG_KEY=seg
CAPTION_KEY=region_caption
VQA_KEY=vqa
DGC_KEY=dgc
TEACHER_ROUTING_FIELD=teacher_key

# Teacher pool: 4 teachers, one replica each.
TEACHER_TP=${TEACHER_TP:-1}
TEACHER_NNODES=${TEACHER_NNODES:-1}
TEACHER_POOL_GPUS=${TEACHER_POOL_GPUS:-$(( 4 * TEACHER_TP ))}
TEACHER_GPU_MEM_UTIL=${TEACHER_GPU_MEM_UTIL:-0.6}

ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}
ROLLOUT_N=${ROLLOUT_N:-1}
ROLLOUT_MAX_NUM_BATCHED_TOKENS=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-8192}
ROLLOUT_ENABLE_CHUNKED_PREFILL=${ROLLOUT_ENABLE_CHUNKED_PREFILL:-False}
ROLLOUT_ENFORCE_EAGER=${ROLLOUT_ENFORCE_EAGER:-True}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1 ))}
MIN_PIXELS=${MIN_PIXELS:-4096}
MAX_PIXELS=${MAX_PIXELS:-2097152}

ACTOR_LR=${ACTOR_LR:-1e-6}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-24000}
LOGPROB_MAX_TOKEN_LEN_PER_GPU=${LOGPROB_MAX_TOKEN_LEN_PER_GPU:-$(( 2 * PPO_MAX_TOKEN_LEN_PER_GPU ))}

DISTILLATION_LOSS_MODE=${DISTILLATION_LOSS_MODE:-k1}
USE_POLICY_GRADIENT=${USE_POLICY_GRADIENT:-True}
DISTILLATION_TOPK=${DISTILLATION_TOPK:-64}
USE_TASK_REWARDS=False

# Cross-domain balancing. When DOMAIN_BALANCE=1 the distillation loss is
# aggregated per data_source domain (each normalized by its OWN global token
# count) instead of a single global token-mean, so long-response domains
# (vqa/dgc) no longer dominate the gradient over short mask-token domains
# (gres/res). Per-domain weights default to equal (1.0 each); override any of
# them to reweight. DOMAIN_BALANCE=0 (default) keeps the original behavior.
DOMAIN_BALANCE=${DOMAIN_BALANCE:-0}
DOMAIN_WEIGHT_SEG=${DOMAIN_WEIGHT_SEG:-1.0}
DOMAIN_WEIGHT_CAPTION=${DOMAIN_WEIGHT_CAPTION:-1.0}
DOMAIN_WEIGHT_VQA=${DOMAIN_WEIGHT_VQA:-1.0}
DOMAIN_WEIGHT_DGC=${DOMAIN_WEIGHT_DGC:-1.0}

TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
SAVE_FREQ=${SAVE_FREQ:-3}
TEST_FREQ=${TEST_FREQ:--1}
RUN_PREFLIGHT=${RUN_PREFLIGHT:-1}
RUN_PREFLIGHT_IMAGE_CHECK=${RUN_PREFLIGHT_IMAGE_CHECK:-0}
########################### end user-adjustable ###########################

export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR=${WANDB_DIR:-/tmp/wandb_logs}
export WANDB_CACHE_DIR=${WANDB_CACHE_DIR:-/tmp/wandb_cache}
export WANDB_CONFIG_DIR=${WANDB_CONFIG_DIR:-/tmp/wandb_config}
export RAY_DEDUP_LOGS=${RAY_DEDUP_LOGS:-0}
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}
export VLLM_ENGINE_ITERATION_TIMEOUT_S=${VLLM_ENGINE_ITERATION_TIMEOUT_S:-1800}
export SP_SIZE


require_model_dir() {
    local name=$1 path=$2
    if [ ! -f "${path}/config.json" ]; then
        echo "[mopd4] ERROR: missing merged HF model for ${name}: ${path}" >&2
        if [ "${name}" = "student" ]; then
            echo "[mopd4] Set STUDENT_MODEL to a merged Hugging Face checkpoint." >&2
        fi
        exit 1
    fi
}

if [[ ${MOPD_DRY_RUN:-0} != 1 ]]; then
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}"
require_model_dir student "${STUDENT_MODEL}"
require_model_dir "${SEG_KEY}" "${SEG_TEACHER_MODEL}"
require_model_dir "${CAPTION_KEY}" "${REGION_TEACHER_MODEL}"
require_model_dir "${VQA_KEY}" "${VQA_TEACHER_MODEL}"
require_model_dir "${DGC_KEY}" "${DGC_TEACHER_MODEL}"

if [ ! -f "${TRAIN_FILE}" ]; then
    echo "[mopd4] ERROR: missing TRAIN_FILE=${TRAIN_FILE}" >&2
    echo "[mopd4] Build it with jobs/mopd/prepare.py or override TRAIN_FILE." >&2
    exit 1
fi

if [ "${RUN_PREFLIGHT}" = "1" ]; then
    PREFLIGHT_ARGS=()
    if [[ ${SAMTOK_MOPD_VQA_SHARED_VOCAB_SIZE:-0} != 0 ]]; then
        PREFLIGHT_ARGS+=(--shared-vqa-vocab)
    fi
    if [ "${RUN_PREFLIGHT_IMAGE_CHECK}" != "1" ]; then
        PREFLIGHT_ARGS+=(--skip-image-check)
    fi
    uv run --no-project --python "${PYTHON_BIN}" python -m modeling.mopd.preflight \
        --student "${STUDENT_MODEL}" \
        --teacher "${SEG_KEY}=${SEG_TEACHER_MODEL}" \
        --teacher "${CAPTION_KEY}=${REGION_TEACHER_MODEL}" \
        --teacher "${VQA_KEY}=${VQA_TEACHER_MODEL}" \
        --teacher "${DGC_KEY}=${DGC_TEACHER_MODEL}" \
        --train-file "${TRAIN_FILE}" \
        --teacher-key "${TEACHER_ROUTING_FIELD}" \
        "${PREFLIGHT_ARGS[@]}"
fi

fi

########################### parameter arrays ###########################
hydra_quote() {
    local value=${1//\\/\\\\}
    value=${value//\"/\\\"}
    printf '"%s"' "${value}"
}
DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$(hydra_quote "${TRAIN_FILE}")"
    data.val_files="$(hydra_quote "${TEST_FILE}")"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.dataloader_num_workers=32
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=64
    data.truncation='error'
    data.image_key=images
    data.image_patch_size=16
    ++data.mm_processor_kwargs.size.shortest_edge=${MIN_PIXELS}
    ++data.mm_processor_kwargs.size.longest_edge=${MAX_PIXELS}
    ++data.apply_chat_template_kwargs.enable_thinking=False
    data.shuffle=True
)

REWARD=(
    reward.custom_reward_function.path="$(hydra_quote "${REWARD_FN_PATH}")"
    reward.custom_reward_function.name=compute_score
)

MODEL=(
    actor_rollout_ref.model.path="$(hydra_quote "${STUDENT_MODEL}")"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.trust_remote_code=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.optim.weight_decay=1e-2
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.grad_clip=1.0
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.freeze_vision_tower=True
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.use_torch_compile=${ACTOR_USE_TORCH_COMPILE:-False}
    actor_rollout_ref.actor.fsdp_config.fsdp_size=${FSDP_SIZE}
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=${SP_SIZE}
    actor_rollout_ref.actor.fsdp_config.param_offload=${ACTOR_PARAM_OFFLOAD:-False}
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD:-False}
    actor_rollout_ref.actor.fsdp_config.offload_policy=${ACTOR_OFFLOAD_POLICY:-False}
)

REF=(
    actor_rollout_ref.ref.strategy=fsdp2
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${LOGPROB_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.fsdp_config.ulysses_sequence_parallel_size=${SP_SIZE}
    actor_rollout_ref.ref.use_torch_compile=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.prompt_length=${MAX_PROMPT_LENGTH}
    actor_rollout_ref.rollout.response_length=${MAX_RESPONSE_LENGTH}
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS}
    actor_rollout_ref.rollout.enable_chunked_prefill=${ROLLOUT_ENABLE_CHUNKED_PREFILL}
    actor_rollout_ref.rollout.enforce_eager=${ROLLOUT_ENFORCE_EAGER}
    actor_rollout_ref.rollout.free_cache_engine=${ROLLOUT_FREE_CACHE_ENGINE:-True}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.n=1
)

TRAINER=(
    trainer.critic_warmup=0
    "trainer.logger=${MOPD_LOGGERS:-[console]}"
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.balance_batch=True
    trainer.default_local_dir="$(hydra_quote "${CKPTS_DIR}")"
    trainer.val_before_train=False
    trainer.save_freq=${SAVE_FREQ}
    trainer.test_freq=${TEST_FREQ}
    trainer.total_epochs=${TOTAL_EPOCHS}
)

DISTILL=(
    distillation.enabled=True
    distillation.n_gpus_per_node=${TEACHER_POOL_GPUS}
    distillation.nnodes=${TEACHER_NNODES}
    distillation.teacher_key=${TEACHER_ROUTING_FIELD}
    +distillation.teacher_models.seg.key="${SEG_KEY}"
    +distillation.teacher_models.seg.model_path="$(hydra_quote "${SEG_TEACHER_MODEL}")"
    +distillation.teacher_models.seg.num_replicas=1
    +distillation.teacher_models.seg.inference.name=${INFER_BACKEND}
    +distillation.teacher_models.seg.inference.tensor_model_parallel_size=${TEACHER_TP}
    +distillation.teacher_models.seg.inference.gpu_memory_utilization=${TEACHER_GPU_MEM_UTIL}
    +distillation.teacher_models.seg.inference.max_model_len=${MAX_MODEL_LEN}
    +distillation.teacher_models.region_caption.key="${CAPTION_KEY}"
    +distillation.teacher_models.region_caption.model_path="$(hydra_quote "${REGION_TEACHER_MODEL}")"
    +distillation.teacher_models.region_caption.num_replicas=1
    +distillation.teacher_models.region_caption.inference.name=${INFER_BACKEND}
    +distillation.teacher_models.region_caption.inference.tensor_model_parallel_size=${TEACHER_TP}
    +distillation.teacher_models.region_caption.inference.gpu_memory_utilization=${TEACHER_GPU_MEM_UTIL}
    +distillation.teacher_models.region_caption.inference.max_model_len=${MAX_MODEL_LEN}
    +distillation.teacher_models.vqa.key="${VQA_KEY}"
    +distillation.teacher_models.vqa.model_path="$(hydra_quote "${VQA_TEACHER_MODEL}")"
    +distillation.teacher_models.vqa.num_replicas=1
    +distillation.teacher_models.vqa.inference.name=${INFER_BACKEND}
    +distillation.teacher_models.vqa.inference.tensor_model_parallel_size=${TEACHER_TP}
    +distillation.teacher_models.vqa.inference.gpu_memory_utilization=${TEACHER_GPU_MEM_UTIL}
    +distillation.teacher_models.vqa.inference.max_model_len=${MAX_MODEL_LEN}
    +distillation.teacher_models.dgc.key="${DGC_KEY}"
    +distillation.teacher_models.dgc.model_path="$(hydra_quote "${DGC_TEACHER_MODEL}")"
    +distillation.teacher_models.dgc.num_replicas=1
    +distillation.teacher_models.dgc.inference.name=${INFER_BACKEND}
    +distillation.teacher_models.dgc.inference.tensor_model_parallel_size=${TEACHER_TP}
    +distillation.teacher_models.dgc.inference.gpu_memory_utilization=${TEACHER_GPU_MEM_UTIL}
    +distillation.teacher_models.dgc.inference.max_model_len=${MAX_MODEL_LEN}
    distillation.distillation_loss.loss_mode=${DISTILLATION_LOSS_MODE}
    distillation.distillation_loss.topk=${DISTILLATION_TOPK}
    distillation.distillation_loss.use_task_rewards=${USE_TASK_REWARDS}
    distillation.distillation_loss.use_policy_gradient=${USE_POLICY_GRADIENT}
    distillation.distillation_loss.loss_max_clamp=10.0
    distillation.distillation_loss.log_prob_min_clamp=-10.0
)

# When cross-domain balancing is on, append per-domain weights. The key is the
# sample's data_source (matches distillation.teacher_key), so gres/res/vqa/dgc
# each get an equal (default) gradient share regardless of response length.
if [ "${DOMAIN_BALANCE}" = "1" ]; then
    DISTILL+=(
        +distillation.distillation_loss.domain_key=${TEACHER_ROUTING_FIELD}
        +distillation.distillation_loss.domain_weights.${SEG_KEY}=${DOMAIN_WEIGHT_SEG}
        +distillation.distillation_loss.domain_weights.${CAPTION_KEY}=${DOMAIN_WEIGHT_CAPTION}
        +distillation.distillation_loss.domain_weights.${VQA_KEY}=${DOMAIN_WEIGHT_VQA}
        +distillation.distillation_loss.domain_weights.${DGC_KEY}=${DOMAIN_WEIGHT_DGC}
    )
fi

# train.sh prepares templates and supplies the remaining protocol overrides.
export VERL_LAUNCHER_NUM_GPUS=$(( NNODES * NGPUS_PER_NODE + TEACHER_NNODES * TEACHER_POOL_GPUS ))
COMMAND=(uv run --no-project --python "${PYTHON_BIN}" python -m modeling.mopd.main
    "${DATA[@]}" "${REWARD[@]}" "${MODEL[@]}" "${ACTOR[@]}"
    "${REF[@]}" "${ROLLOUT[@]}" "${TRAINER[@]}" "${DISTILL[@]}" "$@")
if [[ ${MOPD_DRY_RUN:-0} == 1 ]]; then
    printf 'MOPD command (template and vocabulary guards are prepared at launch):\n'
    printf '%q ' "${COMMAND[@]}"; printf '\n'
    exit 0
fi
cd "${REPO_ROOT}"
exec "${COMMAND[@]}"
