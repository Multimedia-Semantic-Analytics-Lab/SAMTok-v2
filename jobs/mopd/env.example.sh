#!/usr/bin/env bash
# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
#
# Copy to jobs/mopd/paths.local.env, edit it, then source it in Bash.
# Keep machine-specific paths in paths.local.env (ignored by Git).
export MOPD_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export MOPD_RECIPE="${MOPD_RECIPE:-4b}"
export MOPD_MODEL_ROOT="${MOPD_MODEL_ROOT:-${MOPD_REPO_ROOT}/workspace/models/${MOPD_RECIPE}}"
export MOPD_DATA_ROOT="${MOPD_DATA_ROOT:-${MOPD_REPO_ROOT}/workspace/data}"
export MOPD_OUTPUT_ROOT="${MOPD_OUTPUT_ROOT:-${MOPD_REPO_ROOT}/workspace/mopd}"
export MOPD_PYTHON="${MOPD_PYTHON:-/tmp/samtok-mopd-venv/bin/python}"
export VERL_ROOT="${VERL_ROOT:-${MOPD_REPO_ROOT}/third_parts/verl}"

export STUDENT_MODEL="${STUDENT_MODEL:-${MOPD_MODEL_ROOT}/student}"
export SEG_TEACHER_MODEL="${SEG_TEACHER_MODEL:-${MOPD_MODEL_ROOT}/seg_teacher}"
export REGION_TEACHER_MODEL="${REGION_TEACHER_MODEL:-${MOPD_MODEL_ROOT}/caption_teacher}"
export VQA_TEACHER_MODEL="${VQA_TEACHER_MODEL:-${MOPD_MODEL_ROOT}/vqa_teacher}"
export DGC_TEACHER_MODEL="${DGC_TEACHER_MODEL:-${MOPD_MODEL_ROOT}/dgc_teacher}"
export SAMTOK_CODEC="${SAMTOK_CODEC:-MSALabPKU/SAMTok-v2-Tokenizer}"
export SAM2_CKPT_PATH="${SAM2_CKPT_PATH:-}"

export SAMTOK_MOPD_DATA_MIX="${SAMTOK_MOPD_DATA_MIX:-original}"
case "${SAMTOK_MOPD_DATA_MIX}" in
    original) MOPD_DATA_SUBDIR=mopd_100k ;;
    balanced) MOPD_DATA_SUBDIR=mopd_100k_balanced ;;
    *) echo 'SAMTOK_MOPD_DATA_MIX must be original or balanced' >&2; return 2 ;;
esac
export DATA_DIR="${DATA_DIR:-${MOPD_DATA_ROOT}/${MOPD_DATA_SUBDIR}}"
export TRAIN_FILE="${TRAIN_FILE:-${DATA_DIR}/train.parquet}"
export TEST_FILE="${TEST_FILE:-${DATA_DIR}/smoke.parquet}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-samtokv2_mopd}"
export CKPTS_DIR="${SAMTOK_MOPD_CKPTS_DIR:-${CKPTS_DIR:-${MOPD_OUTPUT_ROOT}/${EXPERIMENT_NAME}/checkpoints}}"
export MOPD_RUNTIME_DIR="${MOPD_RUNTIME_DIR:-${MOPD_OUTPUT_ROOT}/${EXPERIMENT_NAME}/runtime}"

# Keyed TFRecord image pools (read with tfd-utils). JSON array preserves spaces in paths/globs.
# Example: export MOPD_IMAGE_GLOBS='["/path/to/images/*.tfrecord::/path/to/images.index"]'
export MOPD_IMAGE_GLOBS="${MOPD_IMAGE_GLOBS:-[]}"
export MOPD_IMAGE_ROOT="${MOPD_IMAGE_ROOT:-${MOPD_DATA_ROOT}/images}"
# Optional local byte-preserving cache on fast disk when TFRecords live on network storage.
export SAMTOK_LOCAL_IMAGE_CACHE="${SAMTOK_LOCAL_IMAGE_CACHE:-}"
export SAMTOK_PRIOR_IMAGE_CACHES="${SAMTOK_PRIOR_IMAGE_CACHES:-}"
# Optional CUDA forward-compatibility libraries supplied by the host/container.
export MOPD_CUDA_COMPAT_DIR="${MOPD_CUDA_COMPAT_DIR:-}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-${MOPD_OUTPUT_ROOT}/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-${MOPD_OUTPUT_ROOT}/cache/wandb}"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-${MOPD_OUTPUT_ROOT}/config/wandb}"
