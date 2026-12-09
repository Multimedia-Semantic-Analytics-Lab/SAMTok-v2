#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Stage 2a — RES Expert RL (Dr. GRPO on RES / GRES / MRRS with codec mask rewards).
#
# Paper defaults:
#   - 32 prompts/step (8 RES + 6 pos GRES + 6 no-target GRES + 12 MRRS), data.shuffle=False
#   - 8 rollouts/prompt, temperature=1.0, max_prompt=1024, max_response=256
#   - Dr. GRPO (norm_adv_by_std_in_grpo=False), lr=1e-6, kl_loss_coef=0.005, clip=[0.2, 0.28], 96 steps
#   - Vision tower frozen; companion codec server runs modeling.rl.codec_server on CODEC_GPU.
#
# Usage:
#   MODEL_PATH="$OUT_DIR/expert_sft_4b/merged" DATA_DIR="$DATA_DIR/rl_res" CKPTS_DIR="$OUT_DIR/res_expert_rl" \
#       MOPD_IMAGE_GLOBS='["/path/to/images/*.tfrecord"]' \
#       bash jobs/rl/grpo_res.sh [--dry-run] [extra Hydra overrides...]
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
VERL_ROOT=${VERL_ROOT:-${REPO_ROOT}/third_parts/verl}
RL_PYTHON=${RL_PYTHON:-${SAMTOKV2_ENV_ROOT:-/tmp/samtokv2_envs}/rl/bin/python}
CODEC_PYTHON=${CODEC_PYTHON:-${SAMTOKV2_ENV_ROOT:-/tmp/samtokv2_envs}/tokenizer/bin/python}

MODE=train
if [[ ${1:-} == --help ]]; then
    echo "Usage: MODEL_PATH=<hf_dir> DATA_DIR=<rl_data_dir> CKPTS_DIR=<out_dir> $0 [--dry-run] [Hydra overrides]"
    exit 0
fi
if [[ ${1:-} == --dry-run ]]; then
    MODE=dry-run
    shift
fi

PROJECT_NAME=${PROJECT_NAME:-samtokv2_rl}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-res_expert_drgrpo}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
MODEL_PATH=${MODEL_PATH:-${REPO_ROOT}/workspace/models/expert_sft}
DATA_DIR=${DATA_DIR:-${REPO_ROOT}/workspace/data/rl_res}
TRAIN_FILE=${TRAIN_FILE:-${DATA_DIR}/train.parquet}
ROWS_FILE=${ROWS_FILE:-${DATA_DIR}/rows.jsonl}
CKPTS_DIR=${CKPTS_DIR:-${REPO_ROOT}/workspace/rl/${EXPERIMENT_NAME}/checkpoints}

SAMTOK_CODEC=${SAMTOK_CODEC:-MSALabPKU/SAMTok-v2-Tokenizer}
SAM2_CKPT_PATH=${SAM2_CKPT_PATH:-}
CODEC_PORT=${CODEC_PORT:-18777}
CODEC_GPU=${CODEC_GPU:-$(echo "${CUDA_VISIBLE_DEVICES:-0}" | cut -d, -f1)}

ROLLOUT_N=${ROLLOUT_N:-8}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-256}
MIN_PIXELS=${MIN_PIXELS:-4096}
MAX_PIXELS=${MAX_PIXELS:-2097152}
ACTOR_LR=${ACTOR_LR:-1e-6}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.005}
ENTROPY_COEFF=${ENTROPY_COEFF:-0}
TEMPERATURE=${TEMPERATURE:-1.0}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
TOTAL_STEPS=${TOTAL_STEPS:-96}
ADV_ESTIMATOR=${ADV_ESTIMATOR:-grpo}
NORM_ADV_BY_STD=${NORM_ADV_BY_STD:-False}
LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}
CLIP_LOW=${CLIP_LOW:-0.2}
CLIP_HIGH=${CLIP_HIGH:-0.28}
DATA_SHUFFLE=${DATA_SHUFFLE:-False}
SAVE_FREQ=${SAVE_FREQ:-32}
MICRO_BATCH=${MICRO_BATCH:-8}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.3}
# Paper RES Expert uses adaptive <think> rollouts + think-aware reward parsing;
# set ENABLE_THINKING=False for nothink RL.
ENABLE_THINKING=${ENABLE_THINKING:-True}
USE_SLOT_DATASET=${USE_SLOT_DATASET:-1}

THINK_ON=0
case "${ENABLE_THINKING,,}" in
    true|1|yes) THINK_ON=1 ;;
    false|0|no) THINK_ON=0 ;;
    *) echo "ENABLE_THINKING must be True or False, got '${ENABLE_THINKING}'" >&2; exit 2 ;;
esac
export SAMTOK_REWARD_THINK=${SAMTOK_REWARD_THINK:-${THINK_ON}}

export PYTHONPATH="${VERL_ROOT}:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_IMAGE_SCHEME_MODULES=datalib.mopd_images
export SAMTOK_CODEC_URL="http://127.0.0.1:${CODEC_PORT}/score"
export VERL_FILE_LOGGER_PATH="${CKPTS_DIR}/metrics.jsonl"
export WANDB_MODE=${WANDB_MODE:-disabled}
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export RAY_DEDUP_LOGS=0
export TOKENIZERS_PARALLELISM=false
export VERL_LAUNCHER_NUM_GPUS=${NGPUS_PER_NODE}

ARGS=(
    algorithm.adv_estimator=${ADV_ESTIMATOR}
    algorithm.norm_adv_by_std_in_grpo=${NORM_ADV_BY_STD}
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TRAIN_FILE}"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=8
    data.truncation=error
    data.image_key=images
    data.image_patch_size=16
    ++data.mm_processor_kwargs.size.shortest_edge=${MIN_PIXELS}
    ++data.mm_processor_kwargs.size.longest_edge=${MAX_PIXELS}
    data.shuffle=${DATA_SHUFFLE}
    ++data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING}
    reward.custom_reward_function.path="${REPO_ROOT}/modeling/rl/reward.py"
    reward.custom_reward_function.name=compute_score
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=False
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.optim.weight_decay=0
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BATCH}
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.grad_clip=1.0
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF}
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEFF}
    actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG_MODE}
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_LOW}
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_HIGH}
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.freeze_vision_tower=True
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.fsdp_config.fsdp_size=${NGPUS_PER_NODE}
    actor_rollout_ref.actor.fsdp_config.param_offload=${ACTOR_PARAM_OFFLOAD:-False}
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD:-False}
    actor_rollout_ref.actor.fsdp_config.offload_policy=${ACTOR_OFFLOAD_POLICY:-False}
    actor_rollout_ref.actor.checkpoint.save_contents=${SAVE_CONTENTS:-"['hf_model']"}
    actor_rollout_ref.ref.strategy=fsdp2
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH}
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.prompt_length=${MAX_PROMPT_LENGTH}
    actor_rollout_ref.rollout.response_length=${MAX_RESPONSE_LENGTH}
    actor_rollout_ref.rollout.max_model_len=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH ))
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.temperature=${TEMPERATURE}
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    actor_rollout_ref.rollout.max_num_batched_tokens=16384
    actor_rollout_ref.rollout.enforce_eager=${ROLLOUT_ENFORCE_EAGER:-False}
    actor_rollout_ref.rollout.free_cache_engine=${ROLLOUT_FREE_CACHE_ENGINE:-True}
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${MICRO_BATCH}
    trainer.critic_warmup=0
    "trainer.logger=${RL_LOGGERS:-[console,file]}"
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=1
    trainer.balance_batch=True
    trainer.default_local_dir="${CKPTS_DIR}"
    trainer.val_before_train=False
    trainer.save_freq=${SAVE_FREQ}
    trainer.test_freq=-1
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.total_training_steps=${TOTAL_STEPS}
    trainer.resume_mode=${RESUME_MODE:-disable}
    trainer.max_actor_ckpt_to_keep=${MAX_CKPT_KEEP:-null}
)

if [[ ${USE_SLOT_DATASET} == 1 ]]; then
    ARGS+=(
        data.custom_cls.path=pkg://modeling.rl.slot_dataset
        data.custom_cls.name=SlotRLHFDataset
    )
fi

CODEC_ARGS=(--rows "${ROWS_FILE}" --codec "${SAMTOK_CODEC}" --port "${CODEC_PORT}")
if [[ -n ${SAM2_CKPT_PATH} ]]; then
    CODEC_ARGS+=(--sam2-checkpoint "${SAM2_CKPT_PATH}")
fi
if [[ ${SAMTOK_REWARD_THINK} == 1 ]]; then
    CODEC_ARGS+=(--think)
fi

if [[ ${MODE} == dry-run ]]; then
    printf 'RES Expert Dr. GRPO command (codec server on GPU %s port %s, SAMTOK_REWARD_THINK=%s, adaptive_template=%s):\n' \
        "${CODEC_GPU}" "${CODEC_PORT}" "${SAMTOK_REWARD_THINK}" "${THINK_ON}"
    printf 'codec_server: '; printf '%q ' "${CODEC_PYTHON}" -m modeling.rl.codec_server "${CODEC_ARGS[@]}"; printf '\n'
    COMMAND=("${RL_PYTHON}" -m modeling.rl.main "${ARGS[@]}" "$@")
    printf '%q ' "${COMMAND[@]}"; printf '\n'
    exit 0
fi

[[ -f ${MODEL_PATH}/config.json ]] || { echo "Missing MODEL_PATH/config.json: ${MODEL_PATH}" >&2; exit 1; }
[[ -f ${TRAIN_FILE} ]] || { echo "Missing TRAIN_FILE: ${TRAIN_FILE}" >&2; exit 1; }
[[ -f ${ROWS_FILE} ]] || { echo "Missing ROWS_FILE: ${ROWS_FILE}" >&2; exit 1; }
mkdir -p "${CKPTS_DIR}"

if (( THINK_ON )); then
    # Render the adaptive segmentation template ending at '<think>' (not stock '<think>\n')
    # so the policy decides per prompt whether to emit reasoning tokens.
    RUNTIME="${CKPTS_DIR}/runtime"
    mkdir -p "${RUNTIME}"
    "${RL_PYTHON}" -m modeling.mopd.prompt_protocol \
        --model "${MODEL_PATH}" --student-protocol v2 --output "${RUNTIME}/chat_template.jinja"
    TEMPLATE=$("${RL_PYTHON}" -c \
        'import sys; from hydra.core.override_parser.types import QuotedString, Quote; from hydra.core.override_parser.overrides_parser import OverridesParser; text=open(sys.argv[1]).read(); quoted=QuotedString(text, Quote.single).with_quotes(); assert OverridesParser.create().parse_override("x="+quoted).value()==text; print(quoted)' \
        "${RUNTIME}/chat_template.jinja")
    ARGS+=("actor_rollout_ref.model.custom_chat_template=${TEMPLATE}")
fi

COMMAND=("${RL_PYTHON}" -m modeling.rl.main "${ARGS[@]}" "$@")

if ! curl -sf "http://127.0.0.1:${CODEC_PORT}/health" >/dev/null; then
    (
        cd "${REPO_ROOT}"
        exec setsid env CUDA_VISIBLE_DEVICES="${CODEC_GPU}" SAMTOK_REWARD_THINK="${SAMTOK_REWARD_THINK}" \
            "${CODEC_PYTHON}" -m modeling.rl.codec_server \
            "${CODEC_ARGS[@]}" > "${CKPTS_DIR}/codec_server.log" 2>&1
    ) &
    CODEC_PID=$!
    trap 'kill -- -${CODEC_PID} 2>/dev/null || kill ${CODEC_PID} 2>/dev/null || true' EXIT
    for _ in $(seq 1 180); do
        curl -sf "http://127.0.0.1:${CODEC_PORT}/health" >/dev/null && break
        kill -0 "${CODEC_PID}" 2>/dev/null || { echo "codec server exited early"; tail -30 "${CKPTS_DIR}/codec_server.log"; exit 1; }
        sleep 5
    done
    curl -sf "http://127.0.0.1:${CODEC_PORT}/health"
fi

cd "${REPO_ROOT}"
exec "${COMMAND[@]}"
