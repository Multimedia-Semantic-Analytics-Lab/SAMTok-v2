#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Four-teacher MOPD. All machine-specific paths come from env.sh.
set -euo pipefail
JOB_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${JOB_ROOT}/env.sh"
REPO_ROOT=${MOPD_REPO_ROOT}
PYTHON_BIN=${MOPD_PYTHON}
MODE=train
if [[ ${1:-} == train ]]; then shift; fi
if [[ ${1:-} == --help ]]; then
    echo "Usage: $0 [train] [--dry-run|--cfg|--preflight-only] [Hydra overrides]"
    exit 0
fi
case "${1:-}" in
    --dry-run) MODE=dry-run; shift ;;
    --cfg) MODE=cfg; shift ;;
    --preflight-only) MODE=preflight; shift ;;
esac
[[ ${SAMTOK_MOPD_DRY_RUN:-0} != 1 ]] || MODE=dry-run

export SAMTOK_MOPD_STUDENT_SEG_PROMPT=${SAMTOK_MOPD_STUDENT_SEG_PROMPT:-v2}
export SAMTOK_MOPD_TEACHER_SEG_PROMPT=${SAMTOK_MOPD_TEACHER_SEG_PROMPT:-v2}
case "${SAMTOK_MOPD_STUDENT_SEG_PROMPT}/${SAMTOK_MOPD_TEACHER_SEG_PROMPT}" in
    v2/v2|old/v2|old/old) ;;
    *) echo 'Supported prompt pairs: v2/v2, old/v2, old/old' >&2; exit 2 ;;
esac
export PROJECT_NAME=${PROJECT_NAME:-samtokv2_mopd}
export SAMTOK_MOPD_RESUME_MODE=${SAMTOK_MOPD_RESUME_MODE:-auto}
# Ignore inherited distributed rendezvous settings for this single-node recipe.
unset RAY_ADDRESS RAY_NAMESPACE MASTER_ADDR MASTER_PORT RANK LOCAL_RANK WORLD_SIZE \
    LOCAL_WORLD_SIZE GROUP_RANK NODE_RANK VLLM_HOST_IP VLLM_PORT HOST_IP
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
IFS=',' read -ra VISIBLE_GPUS <<< "${CUDA_VISIBLE_DEVICES}"
export NNODES=${NNODES:-1} NGPUS_PER_NODE=${NGPUS_PER_NODE:-4} GEN_TP=${GEN_TP:-1} SP_SIZE=${SP_SIZE:-1}
export FSDP_SIZE=${FSDP_SIZE:-$(( NNODES * NGPUS_PER_NODE ))}
export TEACHER_NNODES=${TEACHER_NNODES:-1} TEACHER_POOL_GPUS=${TEACHER_POOL_GPUS:-4} TEACHER_TP=${TEACHER_TP:-1}
export TEACHER_GPU_MEM_UTIL=${TEACHER_GPU_MEM_UTIL:-0.75}
if (( TEACHER_NNODES * TEACHER_POOL_GPUS != 4 * TEACHER_TP )); then
    echo 'Teacher pool must contain exactly four TP-sized teacher replicas' >&2; exit 2
fi
if [[ -z ${MOPD_RAY_ADDRESS:-} ]] && (( NNODES != 1 || TEACHER_NNODES != 1 || NGPUS_PER_NODE + TEACHER_POOL_GPUS > ${#VISIBLE_GPUS[@]} )); then
    echo 'Local GPU layout does not fit; configure MOPD_RAY_ADDRESS for an existing cluster' >&2; exit 2
fi
export TEACHER_ROUTING_FIELD=teacher_key SEG_KEY=seg
export CAPTION_KEY=region_caption VQA_KEY=vqa
export DGC_KEY=dgc DOMAIN_BALANCE=1 NO_RUNTIME_ENV=1 RUN_PREFLIGHT=${RUN_PREFLIGHT:-1}
export DISTILLATION_LOSS_MODE=k1 USE_TASK_REWARDS=False
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128} PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-128}
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-1} SAVE_FREQ=${SAVE_FREQ:-100} TEST_FREQ=${TEST_FREQ:--1}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096} MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
export MAX_MODEL_LEN=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1 ))
export MIN_PIXELS=${MIN_PIXELS:-4096} MAX_PIXELS=${MAX_PIXELS:-2097152}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192} ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.50}
export ACTOR_USE_TORCH_COMPILE=${ACTOR_USE_TORCH_COMPILE:-False} ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-False}
export ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-True} ACTOR_OFFLOAD_POLICY=${ACTOR_OFFLOAD_POLICY:-False}
export ROLLOUT_ENFORCE_EAGER=${ROLLOUT_ENFORCE_EAGER:-False} WANDB_MODE=${WANDB_MODE:-offline} HYDRA_FULL_ERROR=1
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}

# A dry run prints the actual backend argument arrays without loading models or Ray.
if [[ ${MODE} == dry-run ]]; then
    export MOPD_DRY_RUN=1
    exec bash "${JOB_ROOT}/launch.sh" "$@"
fi
[[ -x ${PYTHON_BIN} ]] || { echo "Set MOPD_PYTHON to the RL environment's Python" >&2; exit 1; }
# Validate inputs and prepare the segmentation template and VQA token guard.
for model in "${STUDENT_MODEL}" "${SEG_TEACHER_MODEL}" "${REGION_TEACHER_MODEL}" "${VQA_TEACHER_MODEL}" "${DGC_TEACHER_MODEL}"; do
    [[ -f ${model}/config.json ]] || { echo "Missing HF model: ${model}" >&2; exit 1; }
done
for file in "${TRAIN_FILE}" "${TEST_FILE}"; do
    [[ -f ${file} ]] || { echo "Missing parquet: ${file}" >&2; exit 1; }
done
RUNTIME=${MOPD_RUNTIME_DIR}
mkdir -p "${RUNTIME}"
export SAMTOK_MOPD_STOCK_TEMPLATE=${RUNTIME}/stock_chat_template.jinja
uv run --no-project --python "${PYTHON_BIN}" python -m modeling.mopd.prompt_protocol \
    --model "${STUDENT_MODEL}" --student-protocol "${SAMTOK_MOPD_STUDENT_SEG_PROMPT}" \
    --output "${RUNTIME}/chat_template.jinja" --stock-output "${SAMTOK_MOPD_STOCK_TEMPLATE}"
TEMPLATE=$(uv run --no-project --python "${PYTHON_BIN}" python -c \
    'import sys; from hydra.core.override_parser.types import QuotedString, Quote; from hydra.core.override_parser.overrides_parser import OverridesParser; text=open(sys.argv[1]).read(); quoted=QuotedString(text, Quote.single).with_quotes(); assert OverridesParser.create().parse_override("x="+quoted).value()==text; print(quoted)' \
    "${RUNTIME}/chat_template.jinja")
# Bound shared VQA IDs by the tokenizer, excluding padded model-head rows.
SAMTOK_MOPD_VQA_SHARED_VOCAB_SIZE=$(uv run --no-project --python "${PYTHON_BIN}" python - <<'PY'
import json, os
from pathlib import Path
from transformers import AutoTokenizer
from modeling.mopd.shared_vocab import shared_vocab_limit
student=AutoTokenizer.from_pretrained(os.environ['STUDENT_MODEL'], local_files_only=True).get_vocab()
teacher=AutoTokenizer.from_pretrained(os.environ['VQA_TEACHER_MODEL'], local_files_only=True).get_vocab()
config=json.loads((Path(os.environ['VQA_TEACHER_MODEL'])/'config.json').read_text())
print(0 if student==teacher else shared_vocab_limit(student,teacher,config.get('text_config',config)['vocab_size']))
PY
)
export SAMTOK_MOPD_VQA_SHARED_VOCAB_SIZE

# Hydra overrides. User overrides are appended after these defaults.
OVERRIDES=("actor_rollout_ref.model.custom_chat_template=${TEMPLATE}"
    "data.dataloader_num_workers=${DATALOADER_NUM_WORKERS:-64}"
    "data.filter_overlong_prompts=${SAMTOK_MOPD_FILTER_OVERLONG_PROMPTS:-True}"
    data.filter_overlong_prompts_workers=64 data.custom_cls.path=pkg://modeling.mopd.dataset
    data.custom_cls.name=SpawnFilterDataset "actor_rollout_ref.rollout.free_cache_engine=${ROLLOUT_FREE_CACHE_ENGINE:-True}" trainer.val_before_train=False
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.no_async_scheduling=True)
export VERL_TEACHER_PROMPT_ADAPTER=modeling.mopd.split_prompt
if [[ ${SAMTOK_MOPD_VQA_SHARED_VOCAB_SIZE} != 0 ]]; then
    export VERL_TEACHER_PROMPT_ADAPTER=modeling.mopd.vqa_shared_vocab
    export SAMTOK_MOPD_AGENT_LOOP_CONFIG=${RUNTIME}/vqa_shared_vocab_agent.yaml
    cat > "${SAMTOK_MOPD_AGENT_LOOP_CONFIG}" <<'YAML'
- name: single_turn_agent
  _target_: modeling.mopd.vqa_shared_vocab.SharedVocabSingleTurnAgentLoop
YAML
    OVERRIDES+=("actor_rollout_ref.rollout.agent.agent_loop_config_path=${SAMTOK_MOPD_AGENT_LOOP_CONFIG}" data.continuous_token.enable=False)
fi
for slot in seg region_caption vqa dgc; do
    OVERRIDES+=("++distillation.teacher_models.${slot}.inference.enforce_eager=${TEACHER_ENFORCE_EAGER:-False}"
        "++distillation.teacher_models.${slot}.inference.engine_kwargs.vllm.no_async_scheduling=True")
done

# Qwen3.5 linear-attention prefill kernel for student rollout and all teachers.
# Default to Triton to mitigate FlashInfer GDN stalls; auto uses vLLM's default.
MOPD_GDN_PREFILL_BACKEND=${MOPD_GDN_PREFILL_BACKEND:-triton}
case "${MOPD_GDN_PREFILL_BACKEND}" in
    auto) ;;
    triton|flashinfer|cutedsl)
        OVERRIDES+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.gdn_prefill_backend=${MOPD_GDN_PREFILL_BACKEND})
        for slot in seg region_caption vqa dgc; do
            OVERRIDES+=(+distillation.teacher_models.${slot}.inference.engine_kwargs.vllm.gdn_prefill_backend=${MOPD_GDN_PREFILL_BACKEND})
        done
        ;;
    *) echo 'MOPD_GDN_PREFILL_BACKEND must be auto, triton, flashinfer or cutedsl' >&2; exit 2 ;;
esac
printf '[MOPD] GDN prefill backend: %s (student and all teachers)\n' "${MOPD_GDN_PREFILL_BACKEND}"

# Resolve resume state before invoking the training backend.
RESUME_SETTINGS=$(uv run --no-project --python "${PYTHON_BIN}" python -m modeling.mopd.resume \
    --directory "${CKPTS_DIR}" --mode "${SAMTOK_MOPD_RESUME_MODE}" --world-size "$(( NNODES * NGPUS_PER_NODE ))" -- "$@")
mapfile -t RESUME_OVERRIDES <<< "${RESUME_SETTINGS}"
printf '[MOPD] Student: %s\n' "${STUDENT_MODEL}"
printf 'Teachers: seg=%s\ncaption=%s\nvqa=%s\ndgc=%s\n' "${SEG_TEACHER_MODEL}" "${REGION_TEACHER_MODEL}" "${VQA_TEACHER_MODEL}" "${DGC_TEACHER_MODEL}"
printf 'Train: %s\nSmoke: %s\nRun: %s\nCheckpoints: %s\n' "${TRAIN_FILE}" "${TEST_FILE}" "${EXPERIMENT_NAME}" "${CKPTS_DIR}"
printf 'Student: %s nodes x %s GPUs; teacher pool: %s nodes x %s GPUs; teacher TP=%s\n' \
    "${NNODES}" "${NGPUS_PER_NODE}" "${TEACHER_NNODES}" "${TEACHER_POOL_GPUS}" "${TEACHER_TP}"
printf 'VQA shared vocab limit: %s; segmentation: %s/%s\n' "${SAMTOK_MOPD_VQA_SHARED_VOCAB_SIZE}" "${SAMTOK_MOPD_STUDENT_SEG_PROMPT}" "${SAMTOK_MOPD_TEACHER_SEG_PROMPT}"
printf 'Resume: %s; path: %s\n' "${RESUME_OVERRIDES[0]#*=}" "${RESUME_OVERRIDES[1]#*=}"
cd "${REPO_ROOT}"
if [[ ${MODE} == preflight ]]; then
    PREFLIGHT_ARGS=(); if [[ ${SAMTOK_MOPD_VQA_SHARED_VOCAB_SIZE} != 0 ]]; then PREFLIGHT_ARGS+=(--shared-vqa-vocab); fi
    exec uv run --no-project --python "${PYTHON_BIN}" python -m modeling.mopd.preflight \
        --student "${STUDENT_MODEL}" --teacher "seg=${SEG_TEACHER_MODEL}" --teacher "region_caption=${REGION_TEACHER_MODEL}" \
        --teacher "vqa=${VQA_TEACHER_MODEL}" --teacher "dgc=${DGC_TEACHER_MODEL}" --train-file "${TRAIN_FILE}" \
        --teacher-key teacher_key "${PREFLIGHT_ARGS[@]}"
fi
INSPECT_ARGS=()
if [[ ${MODE} == cfg ]]; then
    # The existing inspection entrypoint skips Ray initialization for --cfg.
    INSPECT_ARGS+=(--cfg job --resolve)
fi
exec uv run --no-project --python "${PYTHON_BIN}" bash "${JOB_ROOT}/launch.sh" \
    "${OVERRIDES[@]}" "$@" "${RESUME_OVERRIDES[@]}" "${INSPECT_ARGS[@]}"
